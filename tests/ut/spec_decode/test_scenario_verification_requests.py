# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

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
    _wrap_serving_method,
    install_input_processor_adapter,
)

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
