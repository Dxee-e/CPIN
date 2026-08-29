# CPIN: Causal Positive-Incentive Noise for Generative Language Models

This repository contains the official implementation of **CPIN** (Causal Positive-Incentive Noise), a noise injection framework for enhancing generative large language models without fine-tuning their parameters.

Paper: *CPIN: Causal Positive-Incentive Noise for Generative Language Models* (Knowledge-Based Systems)

## Overview

CPIN reformulates positive-incentive noise as a causal, non-Markovian stochastic process compatible with auto-regressive language generation. It injects task-beneficial noise into the hidden representations of frozen LLMs, improving instruction adherence and knowledge-task execution.

Key features:
- Causal noise injection that respects auto-regressive generation
- Quantum-inspired entangled basis sampling for efficient noise synthesis
- Compatible with frozen LLMs (no parameter fine-tuning required)
- Supports both classification and generation tasks

## Environment Setup

```bash
# Create virtual environment
uv venv --python 3.10.19
source .venv/bin/activate

# Install PyTorch
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128

# Install dependencies
uv pip install transformers tqdm icecream einops black isort pyyaml datasets matplotlib accelerate evaluate scikit-learn flash-attn setuptools tensorly tensorly-torch bert_score mauve-text protobuf sentencepiece
```

Copy `load_env.template` to `load_env` and modify paths according to your system setup, then run `source load_env`.

## Supported Models

- `meta-llama/Llama-3.1-8B-Instruct`
- `Qwen/Qwen2.5-7B-Instruct`
- `mistralai/Mistral-7B-Instruct-v0.3`

## Datasets

| Dataset | Task Type | Metrics |
|---------|-----------|---------|
| SST-2 | Classification | Accuracy, Macro-F1 |
| MRPC | Classification | Accuracy, Macro-F1 |
| MNLI | Classification | Accuracy, Macro-F1 |
| AG News | Classification | Accuracy, Macro-F1 |
| WritingPrompts | Generation | BERTScore, Perplexity |
| CNN/DailyMail | Generation | BERTScore, Perplexity |
| XSum | Generation | BERTScore, Perplexity |
| SQuAD v2 | Generation | BERTScore, Perplexity |

## Usage

### Training

Train the CPIN generator on a specific dataset and model:

```bash
python -m src.train_pn --config configs/basic/{dataset}/train_pn_{model}.yaml
```

### Evaluation

Evaluate the trained CPIN model:

```bash
python -m src.eval_pn --config configs/basic/{dataset}/eval_pn_{model}.yaml
```

### Ablation Studies

Run ablation experiments (disable mu/std):

```bash
python -m src.train_pn --config configs/ablation/{dataset}/train_pn_{model}_{nomu|nostd}.yaml
```

### Non-Causal Variant

```bash
python -m src.train_pn_noncausal --config configs/noncausal/{dataset}/train_pn_{model}.yaml
```

### Random Noise Baseline

```bash
python -m src.eval_pn_random --config configs/random/{dataset}/eval_pn_{model}.yaml
```

## Configuration

Each YAML config file specifies:
- `job_name`: Experiment identifier
- `seed`: Random seed (default: 42)
- `epochs`: Training epochs
- `device`: CUDA device
- `batch_size`: Batch size
- `llm_name`: HuggingFace model name
- `dataset_name`: HuggingFace dataset name
- `pn_config`: CPIN-specific settings
  - `n_heads`: Number of attention heads in the causal layer
  - `entangled_base`: Dimension of the entangled basis noise

## Citation

If you find this work useful, please cite:

```bibtex
@article{du2026cpin,
  title={CPIN: Causal Positive-Incentive Noise for Generative Language Models},
  author={Du, Peng and Wang, Wenxuan and Lu, Yuhu and Shi, Jinjing},
  journal={Knowledge-Based Systems},
  year={2026}
}
```

## License

This project is released for academic research purposes.
