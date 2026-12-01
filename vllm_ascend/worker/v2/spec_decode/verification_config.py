# SPDX-License-Identifier: Apache-2.0

from vllm_ascend.scene_aware_verification import scenario_verification_enabled


def validate_verification_topology(config, mode: str) -> None:
    parallel = config.parallel_config
    if any(
        getattr(parallel, key, 1) != 1
        for key in ("pipeline_parallel_size", "prefill_context_parallel_size", "decode_context_parallel_size")
    ):
        raise ValueError(f"Ascend {mode} verification requires PP=PCP=DCP=1")
    if config.lora_config is not None or getattr(parallel, "enable_dbo", False):
        raise ValueError(f"Ascend {mode} verification does not support LoRA or DBO")


def uses_variable_length_verification(config) -> bool:
    from vllm_ascend.worker.v2.spec_decode.dspark.av_config import adaptive_verification_enabled

    return scenario_verification_enabled(config) or adaptive_verification_enabled(config)


def verification_graph_mode(config) -> str:
    from vllm_ascend.worker.v2.spec_decode.dspark.av_config import GRAPH_MODE_RAGGED, av_graph_mode

    return GRAPH_MODE_RAGGED if scenario_verification_enabled(config) else av_graph_mode()


def validate_scenario_verification_config(config, ascend_config) -> None:
    scenario = ascend_config.scenario_verification_config
    if not scenario.enabled and scenario.default_verify_tokens is None:
        return
    spec = config.speculative_config
    if scenario.default_verify_tokens is not None:
        if spec is None:
            raise ValueError("scenario_verification_config.default_verify_tokens requires speculative decoding")
        scenario.validate_width(spec.num_speculative_tokens + 1)
    if not scenario.enabled:
        return

    parallel = config.parallel_config
    if not config.use_v2_model_runner:
        raise ValueError("Scenario verification requires Model Runner V2")
    if spec is None or spec.method not in {"dspark", "dflash", "eagle", "eagle3", "mtp"}:
        raise ValueError("Scenario verification requires DSpark, DFlash, EAGLE/EAGLE3 or MTP")
    if spec.enable_adaptive_verification:
        raise ValueError("Scenario verification is incompatible with enable_adaptive_verification")
    validate_verification_topology(config, "scenario")
    if parallel.data_parallel_size != 1:
        raise ValueError("Scenario verification requires DP=1")
    if parallel.enable_batch_sharded_sampling or ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size > 0:
        raise ValueError("Scenario verification does not support batch-sharded sampling or independent LM-head TP")
    if (
        config.kv_transfer_config is not None
        or ascend_config.sparse_kv_offload_config.enabled
        or ascend_config.kvpp_config.size != 1
    ):
        raise ValueError("Scenario verification does not support PD, KV offload or KV parallelism")
    if config.model_config.enforce_eager or ascend_config.xlite_graph_config.enabled:
        raise ValueError("Scenario verification requires ACL Graph without enforce_eager or Xlite")
    if config.model_config.is_hybrid and config.cache_config.mamba_cache_mode != "align":
        raise ValueError("Scenario verification with a hybrid model requires Mamba cache mode align")
