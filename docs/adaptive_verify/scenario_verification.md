# 场景感知校验

场景感知校验由请求提供 target 每轮投机 decode 的 token 上限。上限包含一个 anchor。服务配置 `K=7` 时，`expected_verify_tokens=5` 表示每轮最多一个 anchor 加四个 draft token。drafter 每轮仍按原配置生成七个候选。

## 服务配置

以下是 vLLM v0.30.0 的 Ascend MRV2 服务配置示例。

```json
{
  "scenario_verification_config": {
    "enabled": true,
    "default_verify_tokens": null,
    "strict_request_validation": false,
    "log_interval": 50
  }
}
```

将该 JSON 传给 `--additional-config`。默认关闭。开启时，`default_verify_tokens=null` 表示允许全宽 `K+1`。也可以指定 `1` 到 `K+1` 的整数作为服务默认值。合法请求整数超过 `K+1` 时默认裁到上限。设置 `strict_request_validation=true` 可改为拒绝超限请求。设置 `log_interval=0` 可关闭 worker 的周期统计。

当前启动准入为 `DP=PP=PCP=DCP=1` 的标准 MRV2、`FULL_DECODE_ONLY`、FIA 或 FA4 target。Qwen GDN/GQA 混合模型需要 `--mamba-cache-mode align`、`1 <= K <= 15` 和至少一个覆盖 `max_num_seqs` 的图档位。FA4 会检查实际 target 和 draft 后端。场景校验与置信度 AV 互斥。DSA、SFA 和 Indexer 的稀疏组合暂未开放。

## 请求与回滚

Chat Completions、Completions 和 Responses 均使用顶层字段。在 OpenAI Python SDK 中通过 `extra_body` 传递。

```python
client.chat.completions.create(
    model="qwen",
    messages=[{"role": "user", "content": "Write a CSV parser."}],
    extra_body={"expected_verify_tokens": 5},
)
client.completions.create(
    model="qwen",
    prompt="Write a CSV parser.",
    extra_body={"expected_verify_tokens": 5},
)
client.responses.create(
    model="qwen",
    input="Summarize the tool results.",
    extra_body={"expected_verify_tokens": 3},
)
```

离线 `LLM.generate` 可以传入 `SamplingParams(extra_args={"expected_verify_tokens": 5})`。请求值必须是正整数。开启时，显式 `null`、布尔、浮点、字符串、在 `vllm_xargs` 提交同名字段或为 beam search 提供预算，都会收到带有参数名 `expected_verify_tokens` 的错误。关闭并滚动重启服务后，仍携带该字段的客户端请求会继续执行。

## Qwen3.8-27B 与 DSpark 验收示例

```bash
bash examples/scenario_verification/serve_qwen38_dspark.sh 4,5,6,7 43118 7
python examples/scenario_verification/send_chat_requests.py --q-num 16 --port 43118
```

同一后端可用 `SCENARIO_ENABLED=false` 跑全宽基线，用 `--token-ids-file` 保存两轮 greedy 生成的 token IDs。用 `FA4=1` 切到 FA4 target。用 `PROFILE=1` 启用 torch profiler，产物保存在 `/opt/z00830407/current_profiling/` 下。服务启动后 POST `/start_profile`，发送请求，再 POST `/stop_profile`。

检查 worker 日志中的调度候选、实际验证、真实 query token 数和图容量。纯投机 decode 可以使用 ragged FULL。含 prefill、全体请求只验证 anchor 或未匹配图档位时走 eager。用实际图档位和端到端延迟评估性能收益。
