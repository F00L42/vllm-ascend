#!/usr/bin/env bash
# Usage: bash serve_qwen38_dspark.sh DEVICES [PORT] [K]
# Set FA4=1 for FA4 target, SCENARIO_ENABLED=false for a full-width baseline.
# Set PROFILE=1 to write torch profiles under /opt/z00830407/current_profiling.
set -e -o pipefail

devices=${1:?Pass a comma-separated list of available NPU IDs}
port=${2:-43118}
k=${3:-7}
if [[ ! "$k" =~ ^[1-9][0-9]*$ ]]; then
    printf 'K must be a positive integer.
' >&2
    exit 2
fi
model=${MODEL:-/opt/models/Qwen3.8-27B}
draft=${D_MODEL:-/opt/models/Qwen3.8-27B-DSpark-Base}
cann_env=${CANN_ENV:-/opt/cann-9.2.1/set_env.sh}
opp_env=${OPP_ENV:-/usr/local/Ascend/ascend-toolkit/latest/opp/vendors/omni_custom_transformer/bin/set_env.bash}

if [[ -f "$cann_env" ]]; then
    # shellcheck source=/dev/null
    source "$cann_env"
fi
if [[ -f "$opp_env" ]]; then
    export ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:-}
    # shellcheck source=/dev/null
    source "$opp_env"
fi

export ASCEND_RT_VISIBLE_DEVICES="$devices"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ASCEND_FA4_TARGET_ATTN=${FA4:-0}
export VLLM_ASCEND_ENABLE_DSPARK_FIA_SINK=2

IFS=, read -r -a cards <<< "$devices"
max_num_seqs=16
width=$((k + 1))
capture_sizes=$(seq "$width" "$width" "$((max_num_seqs * width))" | paste -sd , -)
scenario_config="{\"scenario_verification_config\":{\"enabled\":${SCENARIO_ENABLED:-true},\"strict_request_validation\":${STRICT:-false},\"log_interval\":${LOG_INTERVAL:-50}}}"
spec_config="{\"method\":\"dspark\",\"model\":\"$draft\",\"num_speculative_tokens\":$k,\"draft_sample_method\":\"greedy\"}"
graph_config="{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[$capture_sizes]}"

profiler_args=()
if [[ ${PROFILE:-0} == 1 ]]; then
    profile_dir="/opt/z00830407/current_profiling/scenario_${port}_$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$profile_dir"
    profiler_args=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$profile_dir\"}")
    printf 'Profiling directory %s\n' "$profile_dir"
fi

exec vllm serve "$model" \
    --served-model-name qwen --host 127.0.0.1 --port "$port" --trust-remote-code \
    --tensor-parallel-size "${#cards[@]}" --data-parallel-size 1 \
    --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs "$max_num_seqs" \
    --block-size 128 --mamba-cache-mode align --enable-prefix-caching --async-scheduling \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
    --compilation-config "$graph_config" --speculative-config "$spec_config" \
    --additional-config "$scenario_config" "${profiler_args[@]}"
