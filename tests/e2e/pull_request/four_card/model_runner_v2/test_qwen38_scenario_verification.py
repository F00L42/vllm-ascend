# SPDX-License-Identifier: Apache-2.0

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import pytest
import requests
from openai import BadRequestError
from prometheus_client.parser import text_string_to_metric_families
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free

TARGET = "/opt/models/Qwen3.8-27B"
DRAFT = "/opt/models/Qwen3.8-27B-DSpark-Base"
K = 7
CONCURRENCY = 16
OUTPUT_TOKENS = 80
FA4_TARGET_LOG = "Ascend causal FA4 selected"
TPOT_METRIC = "vllm:request_time_per_output_token_seconds"
DRAFT_TOKENS_METRIC = "vllm:spec_decode_num_draft_tokens_total"
SCENARIO_STEP_LOG = re.compile(
    r"\[DSPARK-EAGER-AV/scenario\] 1 steps .*?admitted=(\d+)\.00 "
    r"verify_tokens=(\d+)\.00 .*?\| graph=(FULL|NONE)=1 "
    r"\| padded_tokens=(\d+)\.00 \| trimmed_drafts=(\d+)"
)


class VerificationStep(NamedTuple):
    admitted: int
    query_tokens: int
    graph_mode: str
    padded_tokens: int
    trimmed: int


class BatchRun(NamedTuple):
    token_ids: list[list[int]]
    tpot_ms: float
    throughput: float
    scheduled_drafts: int


@pytest.fixture
def paired_checkpoints():
    missing = [path for path in (TARGET, DRAFT) if not Path(path).is_dir()]
    if missing:
        pytest.fail(f"Qwen3.8 DSpark acceptance requires both checkpoint directories. Missing: {missing}")


def _metric_totals(server):
    response = requests.get(server.url_for("metrics"), timeout=30)
    response.raise_for_status()
    names = {f"{TPOT_METRIC}_sum", f"{TPOT_METRIC}_count", DRAFT_TOKENS_METRIC}
    totals = Counter()
    for metric in text_string_to_metric_families(response.text):
        for sample in metric.samples:
            if sample.name in names:
                totals[sample.name] += sample.value
    return totals


def _generate(client, width):
    extra = {
        "return_token_ids": True,
        "ignore_eos": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if width is not None:
        extra["expected_verify_tokens"] = width
    response = client.chat.completions.create(
        model=TARGET,
        messages=[{"role": "user", "content": "Write Python to parse a CSV file and print the first row."}],
        temperature=0,
        max_tokens=OUTPUT_TOKENS,
        extra_body=extra,
    )
    return response.choices[0].model_extra["token_ids"]


def _run_batch(server, client, widths):
    before = _metric_totals(server)
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        output = list(pool.map(lambda width: _generate(client, width), widths))
    elapsed = perf_counter() - start
    delta = _metric_totals(server) - before
    assert all(len(token_ids) == OUTPUT_TOKENS for token_ids in output)
    num_requests = delta[f"{TPOT_METRIC}_count"]
    assert num_requests == len(widths)
    return BatchRun(
        output,
        delta[f"{TPOT_METRIC}_sum"] * 1000 / num_requests,
        sum(map(len, output)) / elapsed,
        int(delta[DRAFT_TOKENS_METRIC]),
    )


def _read_logs(capfd):
    captured = capfd.readouterr()
    return captured.out + captured.err


def _verification_steps(logs):
    return [
        VerificationStep(int(admitted), int(tokens), mode, int(padded), int(trimmed))
        for admitted, tokens, mode, padded, trimmed in SCENARIO_STEP_LOG.findall(logs)
    ]


@pytest.mark.parametrize("fa4", ["0", "1"], ids=["fia", "fa4"])
@wait_until_npu_memory_free()
def test_qwen38_dspark_mixed_verification_widths(fa4, paired_checkpoints, capfd):
    args = [
        "--trust-remote-code",
        "--tensor-parallel-size",
        "4",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        str(CONCURRENCY),
        "--block-size",
        "128",
        "--mamba-cache-mode",
        "align",
        "--enable-prefix-caching",
        "--async-scheduling",
        "--generation-config",
        "vllm",
        "--reasoning-parser",
        "qwen3",
        "--cudagraph-metrics",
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
    ]
    env = {
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ASCEND_FA4_TARGET_ATTN": fa4,
        "VLLM_ASCEND_ENABLE_DSPARK_FIA_SINK": "2",
        "VLLM_LOGGING_LEVEL": "INFO",
    }

    def serve(enabled):
        port = get_open_port()
        scenario_config = {
            "scenario_verification_config": {"enabled": enabled, "strict_request_validation": True, "log_interval": 1}
        }
        server_args = [*args, "--port", str(port), "--additional-config", json.dumps(scenario_config)]
        return RemoteOpenAIServer(TARGET, server_args, auto_port=False, server_port=port, env_dict=env)

    batches = {}
    logs = {}
    with serve(False) as server, server.get_client(timeout=180) as client:
        baseline_startup = _read_logs(capfd)
        assert (FA4_TARGET_LOG in baseline_startup) == (fa4 == "1"), baseline_startup
        _generate(client, None)
        _read_logs(capfd)
        batches["disabled"] = _run_batch(server, client, [None] * CONCURRENCY)
        assert batches["disabled"].scheduled_drafts > 0, "The baseline did not verify speculative drafts"
        logs["disabled"] = _read_logs(capfd)

    with serve(True) as server, server.get_client(timeout=180) as client:
        scenario_startup = _read_logs(capfd)
        assert (FA4_TARGET_LOG in scenario_startup) == (fa4 == "1"), scenario_startup
        for name, widths in (
            ("full_width", [K + 1] * CONCURRENCY),
            ("mixed_width", [None, 1, 3, 5] * (CONCURRENCY // 4)),
            ("anchor_only", [1] * CONCURRENCY),
        ):
            _generate(client, None)
            _read_logs(capfd)
            batches[name] = _run_batch(server, client, widths)
            logs[name] = _read_logs(capfd)
            assert batches[name].token_ids == batches["disabled"].token_ids, f"Greedy token IDs diverged in {name}"

        with pytest.raises(BadRequestError) as error:
            _generate(client, K + 2)
        assert error.value.param == "expected_verify_tokens"

    steps = {name: _verification_steps(logs[name]) for name in ("full_width", "mixed_width", "anchor_only")}
    assert any(step.graph_mode == "FULL" and step.admitted > 0 for step in steps["full_width"]), logs["full_width"]
    assert all(step.trimmed == 0 for step in steps["full_width"]), logs["full_width"]
    assert any(step.graph_mode == "FULL" and step.admitted > 0 and step.trimmed > 0 for step in steps["mixed_width"]), (
        logs["mixed_width"]
    )
    assert any(step.trimmed > 0 for step in steps["anchor_only"]), logs["anchor_only"]
    assert all(step.graph_mode == "NONE" and step.admitted == 0 for step in steps["anchor_only"]), logs["anchor_only"]

    with capfd.disabled():
        for name, batch in batches.items():
            print(f"{name} TPOT={batch.tpot_ms:.2f} ms, throughput={batch.throughput:.2f} tokens/s")
            if name == "disabled":
                print(f"  verified draft rows={batch.scheduled_drafts}")
            if batch_steps := steps.get(name):
                full_steps = [step for step in batch_steps if step.graph_mode == "FULL"]
                print(
                    f"  verified draft rows={sum(step.admitted for step in batch_steps)}, "
                    f"target query rows={sum(step.query_tokens for step in batch_steps)}, "
                    f"FULL={len(full_steps)}/{len(batch_steps)}, "
                    f"FULL buckets={sorted({step.padded_tokens for step in full_steps})}"
                )
            for line in logs[name].splitlines():
                if "| Unpadded Tokens" in line or "| FULL " in line or "| NONE " in line:
                    print(line)
