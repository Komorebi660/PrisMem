#!/bin/bash
# Serve Qwen3-Embedding-8B in the foreground on one GPU.
set -euo pipefail

if (( $# )); then
    echo "Usage: bash model/serve_embedding.sh" >&2
    exit 2
fi

export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ -z "${LOCAL_RANK:-}" ]]; then
    unset LOCAL_RANK
fi

exec vllm serve Qwen/Qwen3-Embedding-8B \
    --host 127.0.0.1 \
    --port 8001 \
    --runner pooling \
    --gpu-memory-utilization 0.94 \
    --max-model-len 40960
