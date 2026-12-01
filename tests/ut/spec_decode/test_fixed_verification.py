# SPDX-License-Identifier: Apache-2.0

from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from pydantic import ValidationError
from vllm.config import SpeculativeConfig
from vllm.exceptions import VLLMValidationError
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import _iter_request_chunks
from vllm.v1.worker.gpu.structured_outputs import _build_grammar_mapping

from vllm_ascend.scene_aware_verification import (
    EXPECTED_VERIFY_TOKENS,
    ScenarioVerificationConfig,
    read_scenario_verification_config,
)
from vllm_ascend.worker.v2.spec_decode.fixed_verification import FixedVerificationManager
from vllm_ascend.worker.v2.spec_decode.verification_config import validate_scenario_verification_config


@pytest.mark.parametrize(
    "fields",
    [
        {"enabled": 1},
        {"enabled": "true"},
        {"strict_request_validation": "false"},
        {"default_verify_tokens": True},
        {"default_verify_tokens": 3.0},
        {"default_verify_tokens": 0},
        {"log_interval": -1},
        {"log_interval": True},
    ],
)
def test_config_requires_strict_types_and_ranges(fields):
    config = SimpleNamespace(additional_config={"scenario_verification_config": fields})
    with pytest.raises(ValidationError):
        read_scenario_verification_config(config)


@pytest.mark.parametrize("value", [True, 5.0, "5", None, 0, -1])
def test_explicit_invalid_budget(value):
    config = ScenarioVerificationConfig(enabled=True)
    with pytest.raises(VLLMValidationError) as error:
        config.resolve({EXPECTED_VERIFY_TOKENS: value}, 8)
    assert error.value.parameter == EXPECTED_VERIFY_TOKENS
    assert ScenarioVerificationConfig().resolve({EXPECTED_VERIFY_TOKENS: value}, 0) is None


def test_defaults_and_clamping_use_the_engine_width():
    config = ScenarioVerificationConfig(enabled=True)
    assert config.resolve({}, 8) == 8
    assert ScenarioVerificationConfig(enabled=True, default_verify_tokens=3).resolve({}, 8) == 3
    assert config.resolve({EXPECTED_VERIFY_TOKENS: 7}, 8) == 7
    assert config.resolve({EXPECTED_VERIFY_TOKENS: 7}, 6) == 6
    strict = ScenarioVerificationConfig(enabled=True, strict_request_validation=True)
    with pytest.raises(VLLMValidationError, match="<= 6"):
        strict.resolve({EXPECTED_VERIFY_TOKENS: 7}, 6)
    with pytest.raises(ValueError, match="default_verify_tokens"):
        ScenarioVerificationConfig(default_verify_tokens=7).validate_width(6)


@pytest.fixture
def scenario_engine():
    spec = SimpleNamespace(
        method="dspark",
        num_speculative_tokens=7,
        enable_adaptive_verification=False,
        num_speculative_tokens_per_batch_size=None,
    )
    spec.uses_dynamic_speculative_decoding = MethodType(SpeculativeConfig.uses_dynamic_speculative_decoding, spec)
    parallel = SimpleNamespace(data_parallel_size=1, enable_batch_sharded_sampling=False)
    model = SimpleNamespace(enforce_eager=False, is_hybrid=True)
    config = SimpleNamespace(
        speculative_config=spec,
        parallel_config=parallel,
        lora_config=None,
        model_config=model,
        cache_config=SimpleNamespace(mamba_cache_mode="align"),
        kv_transfer_config=None,
        use_v2_model_runner=True,
    )
    ascend = SimpleNamespace(
        scenario_verification_config=ScenarioVerificationConfig(enabled=True),
        finegrained_tp_config=SimpleNamespace(lmhead_tensor_parallel_size=0),
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
        kvpp_config=SimpleNamespace(size=1),
        xlite_graph_config=SimpleNamespace(enabled=False),
    )
    return config, ascend


def test_scenario_requires_compatible_engine(scenario_engine):
    config, ascend = scenario_engine
    spec = config.speculative_config
    validate_scenario_verification_config(config, ascend)
    spec.enable_adaptive_verification = True
    with pytest.raises(ValueError, match="enable_adaptive_verification"):
        validate_scenario_verification_config(config, ascend)
    spec.enable_adaptive_verification = False
    config.cache_config.mamba_cache_mode = "all"
    with pytest.raises(ValueError, match="Mamba cache mode align"):
        validate_scenario_verification_config(config, ascend)
    config.cache_config.mamba_cache_mode = "align"
    config.parallel_config.data_parallel_size = 2
    with pytest.raises(ValueError, match="DP=1"):
        validate_scenario_verification_config(config, ascend)


@pytest.mark.parametrize("rollback_k", [None, 3], ids=["remove-speculation", "reduce-draft-width"])
def test_disabled_scenario_keeps_legacy_default_without_blocking_rollback(scenario_engine, rollback_k):
    config, ascend = scenario_engine
    ascend.scenario_verification_config = ScenarioVerificationConfig(enabled=False, default_verify_tokens=6)
    if rollback_k is None:
        config.speculative_config = None
    else:
        config.speculative_config.num_speculative_tokens = rollback_k
    validate_scenario_verification_config(config, ascend)

    ascend.scenario_verification_config = ScenarioVerificationConfig(enabled=True, default_verify_tokens=6)
    with pytest.raises(ValueError, match="default_verify_tokens|requires DSpark"):
        validate_scenario_verification_config(config, ascend)


def test_scenario_rejects_dynamic_draft_width(scenario_engine):
    config, ascend = scenario_engine
    config.speculative_config.num_speculative_tokens_per_batch_size = [(1, 16, 3)]
    with pytest.raises(ValueError, match="num_speculative_tokens_per_batch_size"):
        validate_scenario_verification_config(config, ascend)
    ascend.scenario_verification_config = ScenarioVerificationConfig(enabled=False)
    validate_scenario_verification_config(config, ascend)


def make_manager() -> FixedVerificationManager:
    manager = FixedVerificationManager(ScenarioVerificationConfig(enabled=True), 7, log=False)
    for req, width in {"a": 5, "b": 3, "prefill": 8, "zero": 1, "partial": 6}.items():
        params = SimpleNamespace(extra_args={EXPECTED_VERIFY_TOKENS: width})
        manager.register_request(req, manager.resolve_cap(params))
    return manager


def test_plan_uses_final_row_order_and_preserves_the_scheduled_width():
    manager = make_manager()
    scheduled = {"a": 8, "b": 8, "prefill": 4, "zero": 8, "partial": 3}
    drafts = {"a": [0] * 7, "b": [0] * 7, "zero": [0] * 7, "partial": [0] * 2}
    assert manager.get_num_tokens(scheduled, drafts) == 16
    assert not manager.batch_can_replay(has_prefill=True)

    plan = manager.take_plan(["partial", "zero", "a", "b", "prefill"])
    np.testing.assert_array_equal(plan.scheduled_tokens, [3, 8, 8, 8, 4])
    np.testing.assert_array_equal(plan.scheduled_drafts, [2, 7, 7, 7, 0])
    np.testing.assert_array_equal(plan.query_offsets, [0, 3, 4, 9, 12, 16])
    np.testing.assert_array_equal(plan.logits_offsets, [0, 3, 4, 9, 12, 13])
    assert plan.verified_drafts == 8
    with pytest.raises(RuntimeError, match="No pending"):
        manager.take_plan(list(scheduled))


def test_pure_speculative_graph_allows_zero_rows_and_requires_some_verified_drafts():
    manager = make_manager()
    assert manager.get_num_tokens({"a": 8, "zero": 8}, {"a": [0] * 7, "zero": [0] * 7}) == 6
    assert manager.batch_can_replay(has_prefill=False)
    manager.clear_plan()

    manager.register_request("zero-other", 0)
    zero_requests = {"zero": 8, "zero-other": 8}
    assert manager.get_num_tokens(zero_requests, {req_id: [0] * 7 for req_id in zero_requests}) == 2
    assert not manager.batch_can_replay(has_prefill=False)
    plan = manager.take_plan(list(zero_requests))
    assert plan.verified_drafts == 0
    np.testing.assert_array_equal(plan.scheduled_drafts, [7, 7])
    np.testing.assert_array_equal(plan.query_offsets, [0, 1, 2])
    np.testing.assert_array_equal(plan.logits_offsets, [0, 1, 2])


@pytest.mark.parametrize("full_replay", [False, True])
def test_log_uses_completed_replay_and_actual_batch_rows(full_replay):
    manager = make_manager()
    manager._logger = Mock()
    input_batch = SimpleNamespace(
        has_prefill=False,
        num_reqs=2,
        num_draft_tokens_per_req=np.array([7, 7]),
        num_draft_tokens=4,
        num_tokens=6,
        num_tokens_after_padding=8 if full_replay else 6,
    )
    manager.record_batch(input_batch, full_replay=full_replay, can_replay=True)
    manager._logger.note_graph_mode.assert_called_once_with("FULL" if full_replay else "NONE")
    manager._logger.record.assert_called_once_with(
        num_reqs=2,
        scheduled_drafts=14,
        admitted_drafts=4,
        verify_tokens=6,
        padded_tokens=input_batch.num_tokens_after_padding,
        resident_requests=5,
        resident_cap_total=18,
        fallback_reason=None if full_replay else "no_bucket",
    )


def test_lifecycle_preemption_re_registration_and_slot_reuse():
    manager = make_manager()
    assert manager.resident_cap_total == sum(manager.request_caps.values()) == 18
    manager.remove_request("a")
    manager.remove_request("a")
    assert manager.resident_cap_total == 14
    with pytest.raises(RuntimeError, match="request a"):
        manager.get_num_tokens({"a": 8}, {"a": [0] * 7})
    manager.register_request("a", 4)
    assert manager.resident_cap_total == 18
    manager.register_request("a", 1)
    assert manager.resident_cap_total == 15
    for req_id in list(manager.request_caps):
        manager.remove_request(req_id)
    assert manager.resident_cap_total == 0


def test_stale_duplicate_and_invalid_plans():
    manager = make_manager()
    with pytest.raises(RuntimeError, match="Invalid scheduled width"):
        manager.get_num_tokens({"a": 1}, {"a": [0]})
    assert manager.get_num_tokens({"a": 1, "b": 1}, {}) == 2
    with pytest.raises(RuntimeError, match="still pending"):
        manager.get_num_tokens({"a": 1}, {})
    with pytest.raises(RuntimeError, match="does not match"):
        manager.take_plan(["a", "a"])
    manager.get_num_tokens({"a": 1}, {})
    manager.clear_plan()
    with pytest.raises(RuntimeError, match="No pending"):
        manager.take_plan(["a"])


def test_sampler_chunks_follow_exact_logits_and_grammar_follows_scheduled_drafts():
    manager = make_manager()
    req_ids = ["a", "zero", "partial"]
    manager.get_num_tokens({"a": 8, "zero": 8, "partial": 3}, {"a": [0] * 7, "zero": [0] * 7, "partial": [0] * 2})
    plan = manager.take_plan(req_ids)
    assert list(_iter_request_chunks(plan.logits_offsets, 6)) == [(0, 2), (2, 3)]
    mapping = _build_grammar_mapping(req_ids, ["zero", "a"], plan.logits_offsets, plan.scheduled_drafts, 1, 8)
    assert mapping == [*range(8, 16), *range(8)]
    actual_widths = np.diff(plan.logits_offsets)
    # The device mask applies the prefix through the row's bonus position.
    assert [i for i in mapping if i % 8 < actual_widths[i // 8]] == [8, 0, 1, 2, 3, 4]
