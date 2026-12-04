# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.serve.exception_handling.error_response import create_error_response
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.v1.engine.input_processor import InputProcessor

from vllm_ascend.patch.platform.patch_scene_aware_verification import (
    _adapt_http_request,
    _wrap_chat_startup,
    _wrap_serving_method,
    install_input_processor_adapter,
)
from vllm_ascend.scene_aware_verification import read_scenario_verification_config
from vllm_ascend.scene_verification_rules import SceneDecision
from vllm_ascend.worker.v2.spec_decode.fixed_verification import FixedVerificationManager

REQUESTS = [
    (ChatCompletionRequest, {"messages": [{"role": "user", "content": "Hello"}]}),
    (CompletionRequest, {"prompt": "Hello"}),
    (ResponsesRequest, {"input": "Hello"}),
]
KEY = "expected_verify_tokens"


def engine_config(k=7, *, enabled=True, **fields):
    return SimpleNamespace(
        additional_config={"scenario_verification_config": {"enabled": enabled, **fields}},
        speculative_config=SimpleNamespace(num_speculative_tokens=k) if k else None,
    )


def serving(config):
    return SimpleNamespace(engine_client=SimpleNamespace(vllm_config=config))


@pytest.mark.parametrize("request_cls, data", REQUESTS)
def test_http_transport_passes_the_request_budget_into_sampling_params(request_cls, data):
    request = request_cls.model_validate({**data, KEY: 10, "vllm_xargs": {"keep": "yes"}})
    owner = serving(engine_config())
    adapted = _adapt_http_request(owner, request)
    assert adapted.to_sampling_params(64, {}).extra_args == {KEY: 8, "keep": "yes"}
    assert request.model_extra[KEY] == 10
    assert request.vllm_xargs == {"keep": "yes"}
    assert owner._scenario_verification_dispositions == {"clamped": 1}


@pytest.mark.parametrize("request_cls, data", REQUESTS)
def test_http_disable_removes_both_budgets_without_a_speculator(request_cls, data):
    request = request_cls.model_validate({**data, KEY: None, "vllm_xargs": {KEY: 2, "keep": "yes"}})
    owner = serving(engine_config(0, enabled=False))
    adapted = _adapt_http_request(owner, request)
    assert KEY not in adapted.model_extra
    assert adapted.to_sampling_params(64, {}).extra_args == {"keep": "yes"}
    assert owner._scenario_verification_dispositions == {"ignored": 1}


@pytest.mark.parametrize("request_cls, data", REQUESTS)
@pytest.mark.parametrize(
    "body",
    [
        {KEY: None},
        {KEY: True},
        {KEY: 5.0},
        {KEY: "5"},
        {KEY: 0},
        {KEY: 9},
        {"vllm_xargs": {KEY: 4}},
        {KEY: 3, "vllm_xargs": {KEY: 4}},
    ],
)
def test_http_rejects_before_the_inner_method(request_cls, data, body):
    class Serving:
        engine_client = SimpleNamespace(vllm_config=engine_config(strict_request_validation=True))
        create_error_response = staticmethod(create_error_response)

        async def create(self, request, raw_request=None):
            pytest.fail("Invalid request reached the serving implementation")

    _wrap_serving_method(Serving, "create")
    wrapped = Serving.create
    _wrap_serving_method(Serving, "create")
    assert Serving.create is wrapped
    request = request_cls.model_validate({**data, **body})
    response = asyncio.run(Serving().create(request))
    assert response.error.code == 400
    assert response.error.param == KEY


@pytest.mark.parametrize("request_cls, data", REQUESTS[:2])
def test_beam_search_keeps_its_existing_default_path(request_cls, data):
    owner = serving(engine_config(default_verify_tokens=3))
    request = request_cls.model_validate({**data, "use_beam_search": True})
    assert _adapt_http_request(owner, request) is request
    with pytest.raises(VLLMValidationError, match="beam search"):
        _adapt_http_request(owner, request_cls.model_validate({**data, "use_beam_search": True, KEY: 2}))


def test_responses_preserves_continuation_and_delivery_options():
    owner = serving(engine_config(default_verify_tokens=5))
    request = ResponsesRequest.model_validate(
        {"input": "continue", "background": True, "stream": True, "previous_response_id": "resp_existing"}
    )
    adapted = _adapt_http_request(owner, request)
    assert adapted.background and adapted.stream
    assert adapted.previous_response_id == "resp_existing"
    assert adapted.to_sampling_params(64).extra_args == {KEY: 5}
    assert owner._scenario_verification_dispositions == {"defaulted": 1}


def test_offline_validation_uses_the_bound_engine_without_mutating_params(monkeypatch):
    validated = []

    def validate(self, params, supported_tasks):
        validated.append(params)

    monkeypatch.setattr(InputProcessor, "_validate_params", validate)
    install_input_processor_adapter()
    wrapped = InputProcessor._validate_params
    install_input_processor_adapter()
    assert InputProcessor._validate_params is wrapped

    def processor(k, strict):
        instance = object.__new__(InputProcessor)
        instance.vllm_config = engine_config(k, strict_request_validation=strict)
        return instance

    params = SamplingParams(extra_args={KEY: 7})
    processor(7, True)._validate_params(params, ("generate",))
    small = processor(5, False)
    small._validate_params(params, ("generate",))
    with pytest.raises(VLLMValidationError, match="<= 6"):
        processor(5, True)._validate_params(params, ("generate",))
    assert validated == [params, params]
    assert params.extra_args == {KEY: 7}
    assert small._scenario_verification_dispositions == {"clamped": 1}


@pytest.fixture
def chat_serving_cls():
    class Serving:
        create_error_response = staticmethod(create_error_response)

        def __init__(self, config):
            self.engine_client = SimpleNamespace(vllm_config=config)

        @staticmethod
        def _base_request_id(raw_request, request_id):
            return request_id

        async def create(self, request, raw_request=None):
            if request.use_beam_search:
                return request
            return request.to_sampling_params(64, {})

    _wrap_chat_startup(Serving)
    _wrap_chat_startup(Serving)
    _wrap_serving_method(Serving, "create", match_chat=True)
    return Serving


def chat_request(path="/v1/chat/completions"):
    return SimpleNamespace(method="POST", scope={"route": SimpleNamespace(path=path)})


def test_invalid_rules_fail_chat_startup(tmp_path, chat_serving_cls):
    path = tmp_path / "bad.yaml"
    with pytest.raises(ValueError, match=r"scene_rules_path.*bad.yaml"):
        chat_serving_cls(engine_config(scene_rules_path=str(path)))
    chat_serving_cls(engine_config(0, enabled=False, scene_rules_path=str(path)))


def test_automatic_budget_matches_manual_budget_at_worker_registration(tmp_path, chat_serving_cls):
    path = tmp_path / "scenes.yaml"
    path.write_text(
        "scenes: [{scene: greeting, expected_verify_tokens: 5, text: {strong: [hello]}}]",
        encoding="utf-8",
    )
    config = engine_config(scene_rules_path=str(path), default_verify_tokens=7)
    owner = chat_serving_cls(config)
    # A request must use the startup snapshot even when the file is deleted.
    path.unlink()
    batch_owner = type("BatchServing", (chat_serving_cls,), {})(config)
    assert not hasattr(batch_owner, "_scenario_verification_rules")

    manager = FixedVerificationManager(read_scenario_verification_config(config), 7, log=False)
    http = chat_request()
    for request_id, body in (("automatic", {}), ("manual", {KEY: 5})):
        request = ChatCompletionRequest.model_validate({**REQUESTS[0][1], **body, "request_id": request_id})
        sampling = asyncio.run(owner.create(request, http))
        assert sampling.extra_args == {KEY: 5}
        manager.register_request(request_id, manager.resolve_cap(sampling))
    assert manager.request_caps == {"automatic": 4, "manual": 4}
    assert manager.get_num_tokens({"automatic": 8, "manual": 8}, {"automatic": range(7), "manual": range(7)}) == 10
    assert list(manager.take_plan(["automatic", "manual"]).logits_offsets) == [0, 5, 10]

    request = ChatCompletionRequest.model_validate(REQUESTS[0][1])
    assert asyncio.run(owner.create(request)).extra_args == {KEY: 7}
    assert asyncio.run(owner.create(request, chat_request("/v1/chat/completions/batch"))).extra_args == {KEY: 7}
    fallback = ChatCompletionRequest.model_validate({"messages": [{"role": "user", "content": "unknown"}]})
    assert asyncio.run(owner.create(fallback, http)).extra_args == {KEY: 7}
    no_rules = chat_serving_cls(engine_config())
    assert asyncio.run(no_rules.create(request, http)).extra_args == {KEY: 8}


def test_chat_matches_once_and_explicit_and_beam_never_match(chat_serving_cls):
    owner = chat_serving_cls(engine_config(strict_request_validation=True))
    rules = owner._scenario_verification_rules = Mock()
    rules.match.return_value = SceneDecision("greeting", 5, "text")
    http = chat_request()
    request = ChatCompletionRequest.model_validate(REQUESTS[0][1])
    assert asyncio.run(owner.create(request, http)).extra_args == {KEY: 5}
    rules.match.assert_called_once_with(request.messages, request.tools, 8)
    rules.match.reset_mock()

    explicit = ChatCompletionRequest.model_validate({**REQUESTS[0][1], KEY: 2, "vllm_xargs": {"keep": "yes"}})
    assert asyncio.run(owner.create(explicit, http)).extra_args == {KEY: 2, "keep": "yes"}
    beam = ChatCompletionRequest.model_validate({**REQUESTS[0][1], "use_beam_search": True})
    assert asyncio.run(owner.create(beam, http)) is beam
    for fields in ({KEY: None}, {KEY: 9}, {"vllm_xargs": {KEY: 2}}, {KEY: 2, "use_beam_search": True}):
        invalid = ChatCompletionRequest.model_validate({**REQUESTS[0][1], **fields})
        assert asyncio.run(owner.create(invalid, http)).error.code == 400
    rules.match.assert_not_called()
