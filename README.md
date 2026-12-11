# VEDH-AI

**Version:** `0.1.0` | **Initial Model:** `VEDH-10M` | **License:** Apache License 2.0  
**Repository:** https://github.com/vedhavyasdavuluri0807/VEDH-AI

## 1. Project Introduction

VEDH-AI is an open-source, offline artificial intelligence research project built from scratch in Python and PyTorch. Rather than wrapping external LLMs, pretrained checkpoints, or cloud APIs, Phase 1 implements the full foundational stack locally:

- A custom **byte-level Byte Pair Encoding (BPE) tokenizer** trained solely on local corpora.
- A **decoder-only Transformer** (`VEDH-10M` default architecture) initialized with random weights.
- A **local training engine** with leak-free document splitting, mixed precision, gradient accumulation, and checkpoint resuming.
- A **trainable decision-making head** evaluated inside a **sandboxed simulated environment** alongside random and rule-based baselines.
- A **SQLite episodic memory module** for logging and querying interaction history (strictly distinct from neural weight updates).

## 2. Research Objectives

1. Build transparent, reproducible neural language and decision primitives from scratch without pretrained models or external APIs.
2. Evaluate decision-head generalization on held-out simulated scenarios compared against non-learned baselines.
3. Enforce strict safety boundaries in Phase 1: autonomous decisions run solely inside deterministic in-memory state machines with no shell, OS, network, or unrestricted filesystem access.
4. Report only empirically measured training losses, accuracies, resource footprints, and limitations.

## 3. Architecture Diagram

```text
Input Text / [GOAL] + [OBS] + [STEP] + [CTX]
   │
   ▼
[Byte-Level BPE Tokenizer]  (PAD=0, BOS=1, EOS=2, UNK=3, 256 byte symbols + merges)
   │
   ▼
[Token Embedding (V x D)] + [Learned Positional Embedding (L x D)] + Dropout
   │
   ▼
┌────────────────────────────────────────────────────────────────┐
│ Transformer Block x N (Pre-LN Decoder)                         │
│   x = x + CausalMultiHeadSelfAttention(LayerNorm(x), mask)     │
│   x = x + FeedForward_GELU(LayerNorm(x))                       │
└────────────────────────────────────────────────────────────────┘
   │
   ▼
[Final LayerNorm]
   ├──► [Language Head: Linear(D -> V, tied weights)] ──► Next-Token Logits
   └──► [Decision Head: LayerNorm -> Linear -> GELU -> Linear] ──► 7 Action Logits
                                                                   (masked softmax)
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for component-level details.

## 4. Installation Guide (Windows / Offline)

1. Clone the repository and switch to the development branch:
   ```powershell
   git clone https://github.com/vedhavyasdavuluri0807/VEDH-AI.git
   cd VEDH-AI
   ```
2. Create an isolated Python 3.12 virtual environment and install dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
   .\.venv\Scripts\python.exe -m pip install numpy pytest
   ```
   For CPU-only environments, install PyTorch from default PyPI (`pip install torch numpy pytest`).
3. Verify detected hardware and model configuration:
   ```powershell
   .\.venv\Scripts\python.exe main.py info --config configs/default.json
   ```

## 5. Hardware Requirements

- **Recommended Development Target:** 10+ logical CPU cores, 16 GB RAM, NVIDIA GPU with 6 GB VRAM (e.g., RTX 3050 6 GB), CUDA 12.x+, and ~5 GB free disk space for PyTorch + local checkpoints.
- **CPU / Low-Memory Fallback:** Supported via `configs/lightweight.json` and `configs/smoke_test.json` with automatic CUDA detection and CPU fallback.

## 6. Training Instructions

See [docs/TRAINING.md](docs/TRAINING.md) for detailed training workflows. Quick start using the included example corpus (`data/examples/corpus.txt`):

```powershell
# 1. Train custom byte-level BPE tokenizer
.\.venv\Scripts\python.exe main.py train-tokenizer --config configs/smoke_test.json --dataset data/examples/corpus.txt

# 2. Train language model (next-token prediction)
.\.venv\Scripts\python.exe main.py train-language --config configs/smoke_test.json --dataset data/examples/corpus.txt

# 3. Train decision head independently
.\.venv\Scripts\python.exe main.py train-decision --config configs/smoke_test.json --checkpoint checkpoints/language_latest.pt

# 4. Evaluate language perplexity, held-out decision accuracy, and simulated episodes
.\.venv\Scripts\python.exe main.py evaluate --config configs/smoke_test.json --dataset data/examples/corpus.txt
```

## 7. CLI Commands

| Command | Purpose |
| --- | --- |
| `python main.py info` | Inspect OS, CPU, RAM, disk, PyTorch, CUDA, and exact parameter counts. |
| `python main.py train-tokenizer` | Train byte-level BPE tokenizer from local `.txt` or `.jsonl` files. |
| `python main.py train-language` | Train decoder-only Transformer with validation split and checkpointing. |
| `python main.py train-decision` | Train decision head on supervised trajectories and evaluate held-out scenarios. |
| `python main.py generate` | Sample text autoregressively (`--temperature`, `--top-k`, `--top-p`). |
| `python main.py chat` | Offline chat loop (prints explicit warnings if model is untrained/under-trained). |
| `python main.py simulate` | Run autonomous decision episodes in `SimulatedEnvironment` and log to SQLite. |
| `python main.py evaluate` | Run language, held-out decision, and simulated baseline evaluations. |

## 8. Configuration Guide

| Profile | Path | Vocab | Embed Dim | Layers | Heads | Context | Actual Trainable Params |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smoke Test | `configs/smoke_test.json` | 512 | 64 | 2 | 4 | 64 | 140,551 |
| Lightweight | `configs/lightweight.json` | 2,048 | 128 | 4 | 4 | 256 | 1,101,319 |
| Default (`VEDH-10M`) | `configs/default.json` | 4,096 | 256 | 8 | 8 | 512 | 7,547,911 |

Parameter counts above are exact unique parameter totals measured with `weight_tying=true` (without artificial inflation).

## 9. Dataset Licensing Requirements

- Only train on corpora you own or datasets with compatible open licenses (e.g., CC0, MIT, Apache-2.0, public domain) and retain attribution/license notices.
- Do not commit private, copyrighted, or unlicensed datasets (`data/raw/` and `data/processed/` are excluded by `.gitignore`).
- All files in `data/examples/` are original examples authored for VEDH-AI.

## 10. Model Limitations

- Phase 1 establishes architecture, tooling, and small-scale verification only; **no large-scale pretraining has been performed yet**.
- Untrained or smoke-test checkpoints produce incoherent language output (`chat` warns explicitly when `language_trained` is false or steps < 200).
- Decision-head training in Phase 1 uses synthetic trajectories across controlled state machines; sequential multi-step episode completion remains sensitive to single-step misclassifications.
- SQLite `EpisodicMemory` records interaction history only (`modifies_weights=False`) and does not update neural parameters.
- VEDH-AI makes no claims of consciousness, AGI, or human-level intelligence.

## 11. Actual Benchmark Results (Phase 1 Smoke Verification)

Measured on the local Windows machine (`Intel64 Family 6 Model 183 Stepping 1`, 16 logical cores, 15.77 GiB RAM, `NVIDIA GeForce RTX 3050` 6.0 GB VRAM, Python `3.12.10`, PyTorch `2.14.1+cu126`, CUDA `12.6`) using `configs/smoke_test.json` (`140,551` parameters) and `data/examples/corpus.txt` (25 documents: 20 train / 5 val):

- **Language Smoke Training (40 steps, CUDA):**
  - Initial train loss: `6.247714` -> Final train loss: `5.38137`
  - Validation loss: `5.627304` (Perplexity: `277.9119`)
  - Peak GPU memory allocated: `23.32 MB`
- **Decision Head Training (25 epochs, 44 train examples / 16 held-out examples):**
  - Initial train loss: `1.092378` -> Final train loss: `0.083407`
  - Train classification accuracy: `95.45%` (`0.9545`)
  - Held-out classification accuracy: `75.00%` (`0.75`) vs Random baseline `37.50%` (`0.375`) and Rule baseline `68.75%` (`0.6875`)
- **Held-Out Simulated Episodes (3 unseen scenarios):**
  - Neural `DecisionEngine` episode success rate: `33.33%` (`1/3`, avg reward `-0.3833`, avg steps `7.0`)
  - Random baseline episode success rate: `0.00%` (`0/3`)
  - Rule-based baseline episode success rate: `0.00%` (`0/3`)
- **Automated Test Suite (`pytest -v`):** `10 passed` (`10/10`).

## 12. Contribution Guidelines

1. Fork or branch from `feature/neural-foundation`.
2. Keep changes modular, well-typed, and strictly offline-compatible (no external AI APIs or pretrained weights).
3. Add or update `pytest` coverage in `tests/` and verify all tests pass before opening a pull request.
4. Report only directly observed metrics and hardware details.

## 13. License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full license text.
