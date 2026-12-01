# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from openai import BadRequestError
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free

TARGET = "/opt/models/Qwen3.8-27B"
DRAFT = "/opt/models/Qwen3.8-27B-DSpark-Base"
K = 7


@pytest.mark.skipif(
    not (Path(TARGET).is_dir() and Path(DRAFT).is_dir()), reason="Requires the paired Qwen3.8 checkpoints"
)
@pytest.mark.parametrize("fa4", ["0", "1"], ids=["fia", "fa4"])
@wait_until_npu_memory_free()
def test_qwen38_dspark_mixed_verification_widths(fa4):
    port = get_open_port()
    args = [
        "--port",
        str(port),
        "--trust-remote-code",
        "--tensor-parallel-size",
        "4",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "16",
        "--block-size",
        "128",
        "--mamba-cache-mode",
        "align",
        "--enable-prefix-caching",
        "--async-scheduling",
        "--reasoning-parser",
        "qwen3",
        "--compilation-config",
        json.dumps(
            {
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "cudagraph_capture_sizes": [8, 16, 32, 64, 96, 128],
            }
        ),
        "--speculative-config",
        json.dumps(
            {
                "method": "dspark",
                "model": DRAFT,
                "num_speculative_tokens": K,
                "draft_sample_method": "greedy",
            }
        ),
        "--additional-config",
        json.dumps(
            {
                "scenario_verification_config": {"enabled": True, "strict_request_validation": True, "log_interval": 1},
            }
        ),
    ]
    env = {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ASCEND_FA4_TARGET_ATTN": fa4,
        "VLLM_ASCEND_ENABLE_DSPARK_FIA_SINK": "2",
    }
    with (
        RemoteOpenAIServer(TARGET, args, auto_port=False, server_port=port, env_dict=env) as server,
        server.get_client(timeout=180) as client,
    ):

        def generate(width):
            extra = {"return_token_ids": True, "chat_template_kwargs": {"enable_thinking": False}}
            if width is not None:
                extra["expected_verify_tokens"] = width
            response = client.chat.completions.create(
                model=TARGET,
                messages=[{"role": "user", "content": "Write Python to parse a CSV file and print the first row."}],
                temperature=0,
                max_tokens=80,
                extra_body=extra,
            )
            return response.choices[0].model_extra["token_ids"]

        expected = generate(K + 1)
        assert len(expected) > K
        with ThreadPoolExecutor(max_workers=16) as pool:
            for actual in pool.map(generate, [None, 1, 3, 5] * 4):
                assert actual == expected
        with pytest.raises(BadRequestError) as error:
            generate(K + 2)
        assert error.value.param == "expected_verify_tokens"
