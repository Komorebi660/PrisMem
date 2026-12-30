<div align="center">
  <img src="assets/logo.svg" width="400"/>
</div>

<h1 align="center">PrisMem: Capability-Driven Self-Evolution of Agent Memory</h1>

<p align="center">
    | <a href="https://fionna-yrfeng.github.io/PrisMem/"><b>Project Page</b></a> |
    <a href="https://arxiv.org/pdf/2610.06361"><b>Paper</b></a> |
    <a href="https://huggingface.co/papers/2610.06361"><b>Hugging Face</b></a> |
</p>


**PrisMem** is a capability-driven self-evolution framework for agent memory. Traditional holistic evolution optimizes a single aggregate score from mixed feedback, which can obscure revision directions and mask capability-specific gains. PrisMem lifts the search space to multiple capability dimensions, preserving local breakthroughs and expanding the exploration boundary through three stages:
- **Stage I (Cold Start):** rapidly establishes a balanced base program across capabilities.
- **Stage II (Capability Refinement):** refines capability specialists via dependency-aware capability selection and history-guided diagnosis.
- **Stage III (Trace-guided Integration):** consolidates complementary optimizations into a unified memory program using paired differential cases.

<div align="center">
  <img src="assets/PrisMem_overview.png" width="700"/>
  <p><em>PrisMem Overview</em></p>
</div>

Main experimental results are:

<div align="center">
  <img src="assets/results.png" width="900"/>
  <p><em>Score vs. Token Usage of Final Evolved Memory Programs and Static Baselines</em></p>
</div>



## 🛠️ Installation

To set up the environment, we recommend installing the dependencies in a Conda environment:

```bash
conda create -n prismem python=3.12 -y
conda activate prismem
pip install -r requirements.txt
```

### Backend Model Serving

We also provide scripts to serve open-source models (e.g., [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B)) locally via vLLM. With CUDA 13.0, you can install the required packages by the following command:

```bash
pip install 'vllm==0.26.0' 'transformers==5.8.1'
```

The model weights can be downloaded with:

```bash
bash model/download_models.sh all
```

You can then launch the endpoints as follows, and we recommend running each in a separate `tmux` session to keep them active in the background:

```bash
# Start the LLM
CUDA_VISIBLE_DEVICES=0,1,2,3 bash model/serve_llm.sh

# Start the embedding model
CUDA_VISIBLE_DEVICES=4 bash model/serve_embedding.sh
```

By default, the LLM service listens on `127.0.0.1:8004` and the embedding service on `127.0.0.1:8001`. If you modify the host/port in the [scripts](./model) or connect to existing OpenAI-compatible endpoints, configure the target addresses through environment variables before running the experiments:

```bash
export VLLM_BASE_URL=http://127.0.0.1:8004/v1
export EMB_BASE_URL=http://127.0.0.1:8001/v1
export EMB_MODEL_NAME=Qwen/Qwen3-Embedding-8B
```

## 🚀 Evolution and Evaluation

> [!NOTE]
> Due to the stochastic nature of LLM decoding, evolution and evaluation results may vary slightly from those reported in the paper.

You can run the experiments by the following commands:

```bash
# Evolve a memory program on BEAM-100K
python -u runner.py --mode train --dataset beam --store-dir results/prismem_beam

# Evaluate the evolved program on BEAM-1M
python -u runner.py --mode test --dataset beam --store-dir results/prismem_beam
```

The main command-line options include:

- `--llm-name`: LLM model name (default: `Qwen/Qwen3.8-27B`).
- `--dataset`: benchmark dataset, one of `beam`, `longmemeval`, or `ama` (required).
- `--iterations`: number of evolution iterations (default: `20`).
- `--workers`, `--extract-workers`, `--judge-workers`: concurrency limits (defaults: `6`, `16`, `16`).
- `--store-dir`: output directory (default: `results/prismem/<timestamp>`).
- `--program`: path to the evolved program (`artifact.json`) for evaluation (default: `<store-dir>/artifact.json`).

### Estimated Runtime

With the default concurrency settings on 4×A100 GPUs for Qwen3.8-27B and 1×A100 GPU for Qwen3-Embedding-8B, approximate wall-clock runtimes are:

| Benchmark | Evolution (`train`, 20 iters) | Evaluation (`test`) |
| :--- | :---: | :---: |
| BEAM | ~10 h | ~5 h |
| LongMemEval | ~30 h | ~20 h |
| AMA-Bench | ~60 h | ~2 h |


## 📘 Citation

If you find this work useful, please consider citing our paper:

```bibtex
@misc{chen2026capability,
  title={Capability-Driven Self-Evolution of Agent Memory}, 
  author={Yaoqi Chen and Yuru Feng and Qianxi Zhang and Baotong Lu and Jianan Lu and Zhirui Wang and Shusen Xu and Zewen Jin and Zengzhong Li and Cheng Li and Qi Chen},
  year={2026},
  eprint={2610.06361},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2610.06361}
}
```
