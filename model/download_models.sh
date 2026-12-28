#!/bin/bash
# Download Qwen chat and/or embedding weights into HF_HOME.
set -euo pipefail

llm="Qwen/Qwen3.8-27B"
embedding="Qwen/Qwen3-Embedding-8B"

case "$*" in
    ""|qwen) models=("$llm") ;;
    embed) models=("$embedding") ;;
    all) models=("$llm" "$embedding") ;;
    *)
        echo "Usage: bash model/download_models.sh [qwen|embed|all]" >&2
        exit 2
        ;;
esac

export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}"
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_TELEMETRY=1

for model in "${models[@]}"; do
    echo "Downloading $model to $HF_HOME"
    hf download "$model"
done
