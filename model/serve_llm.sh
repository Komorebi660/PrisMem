#!/bin/bash
# Serve Qwen3.8-27B in the foreground on four GPUs.
set -euo pipefail

if (( $# )); then
    echo "Usage: bash model/serve_llm.sh" >&2
    exit 2
fi

export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

if [[ -z "${LOCAL_RANK:-}" ]]; then
    unset LOCAL_RANK
fi

exec vllm serve Qwen/Qwen3.8-27B \
    --host 127.0.0.1 \
    --port 8004 \
    --tensor-parallel-size 4 \
    --max-model-len 262144 \
    --gpu-memory-utilization 0.95 \
    --reasoning-parser qwen3 \
    --dtype bfloat16 \
    --language-model-only \
    --enable-prefix-caching
