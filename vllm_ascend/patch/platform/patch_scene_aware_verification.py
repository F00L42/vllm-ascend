# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from functools import wraps

from vllm.exceptions import VLLMValidationError
from vllm.logger import logger

from vllm_ascend.scene_aware_verification import (
    EXPECTED_VERIFY_TOKENS,
    read_scenario_verification_config,
    verification_error,
)
from vllm_ascend.scene_verification_rules import load_scene_rules


def _record_disposition(owner, disposition: str) -> None:
    counts = getattr(owner, "_scenario_verification_dispositions", None)
    if counts is None:
        counts = owner._scenario_verification_dispositions = Counter()
    counts[disposition] += 1
    logger.debug("Scenario verification request dispositions: %s", dict(counts))
    if disposition in ("ignored", "clamped"):
        logger.warning_once("Scenario verification request budget %s", disposition)


def _resolve_budget(owner, config, extra_args, max_width):
    present = extra_args is not None and EXPECTED_VERIFY_TOKENS in extra_args
    try:
        budget = config.resolve(extra_args, max_width)
    except VLLMValidationError:
        _record_disposition(owner, "rejected")
        raise
    if present and budget is None:
        _record_disposition(owner, "ignored")
    elif not present and budget is not None:
        _record_disposition(owner, "defaulted")
    elif present and budget != extra_args[EXPECTED_VERIFY_TOKENS]:
        _record_disposition(owner, "clamped")
    return budget


def _adapt_http_request(serving, request, chat_http_request=None):
    key = EXPECTED_VERIFY_TOKENS
    raw = request.model_extra or {}
    xargs = request.vllm_xargs or {}
    vllm_config = serving.engine_client.vllm_config
    config = read_scenario_verification_config(vllm_config)
    has_budget = key in raw
    has_internal_budget = key in xargs
    beam = getattr(request, "use_beam_search", False)
    if config.enabled:
        if has_internal_budget:
            _record_disposition(serving, "rejected")
            raise verification_error("Use the top-level expected_verify_tokens field instead of vllm_xargs")
        if has_budget and beam:
            _record_disposition(serving, "rejected")
            raise verification_error("expected_verify_tokens is incompatible with beam search")
        if beam:
            return request
        max_width = vllm_config.speculative_config.num_speculative_tokens + 1
        rules = getattr(serving, "_scenario_verification_rules", None) if chat_http_request is not None else None
        decision = None
        if rules is not None and not has_budget:
            decision = rules.match(request.messages, request.tools, config.resolve(None, max_width))
        budget_args = {key: decision.budget} if decision is not None and decision.scene is not None else raw
        budget = _resolve_budget(serving, config, budget_args, max_width)
        if rules is not None:
            logger.debug(
                "Scenario verification request_id=%r scene=%r budget=%d source=%s fallback_reason=%s",
                f"chatcmpl-{serving._base_request_id(chat_http_request, request.request_id)}",
                decision.scene if decision is not None else None,
                budget,
                decision.source if decision is not None else "explicit",
                decision.reason if decision is not None else None,
            )
        xargs = {**xargs, key: budget}
    elif has_budget or has_internal_budget:
        _record_disposition(serving, "ignored")
        xargs = {name: value for name, value in xargs.items() if name != key}
    else:
        return request

    adapted = request.model_copy(update={"vllm_xargs": xargs or None})
    if has_budget:
        adapted.model_extra.pop(key)
    return adapted


def _wrap_chat_startup(serving_cls) -> None:
    original = serving_cls.__init__
    if getattr(original, "_ascend_scenario_verification", False):
        return

    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        # The batch endpoint inherits this constructor. Only standard chat owns rules.
        if type(self) is not serving_cls:
            return
        vllm_config = self.engine_client.vllm_config
        config = read_scenario_verification_config(vllm_config)
        if config.enabled and config.scene_rules_path is not None:
            max_width = vllm_config.speculative_config.num_speculative_tokens + 1
            self._scenario_verification_rules = load_scene_rules(config.scene_rules_path, max_width)

    initialize._ascend_scenario_verification = True
    serving_cls.__init__ = initialize


def _wrap_serving_method(serving_cls, method_name, *, match_chat=False) -> None:
    original = getattr(serving_cls, method_name)
    if getattr(original, "_ascend_scenario_verification", False):
        return

    @wraps(original)
    async def create(self, request, raw_request=None):
        chat_http_request = None
        if match_chat and raw_request is not None:
            route = raw_request.scope.get("route")
            if raw_request.method == "POST" and getattr(route, "path", None) == "/v1/chat/completions":
                chat_http_request = raw_request
        try:
            request = _adapt_http_request(self, request, chat_http_request)
        except VLLMValidationError as exc:
            return self.create_error_response(exc, param=exc.parameter)
        return await original(self, request, raw_request)

    create._ascend_scenario_verification = True
    setattr(serving_cls, method_name, create)


def install_http_request_adapters() -> None:
    # Imports are delayed until the platform registers CLI or API server hooks.
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.entrypoints.openai.responses.serving import OpenAIServingResponses

    _wrap_chat_startup(OpenAIServingChat)
    _wrap_serving_method(OpenAIServingChat, "_create_chat_completion", match_chat=True)
    _wrap_serving_method(OpenAIServingCompletion, "_create_completion")
    _wrap_serving_method(OpenAIServingResponses, "_create_responses")


def install_input_processor_adapter() -> None:
    # InputProcessor imports the active platform through vLLM's plugin loader.
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine.input_processor import InputProcessor

    original = InputProcessor._validate_params
    if getattr(original, "_ascend_scenario_verification", False):
        return

    @wraps(original)
    def validate(self, params, supported_tasks):
        if isinstance(params, SamplingParams):
            config = read_scenario_verification_config(self.vllm_config)
            spec = self.vllm_config.speculative_config
            max_width = spec.num_speculative_tokens + 1 if config.enabled else 0
            _resolve_budget(self, config, params.extra_args, max_width)
        return original(self, params, supported_tasks)

    validate._ascend_scenario_verification = True
    InputProcessor._validate_params = validate
