# VEDH-AI

**Local dataset milestone** · [Windows setup and synthetic run](docs/DATASET_PIPELINE.md) · [Memory benchmarks](docs/HARDWARE_REQUIREMENTS.md) · [Licensing](docs/DATASET_LICENSES.md) · [Open dependency findings](docs/DEPENDENCY_AUDIT.md)

The new vedh-data CLI combines a Rust worker with an embedded Python adapter. It writes resumable, deduplicated train, validation and test splits for the existing BPE and training pipeline. This work is pending security review.

**Version:** `0.3.0` | **Default Model:** `VEDH-7.5M` (`7,547,911` trainable parameters) | **License:** Apache License 2.0  
**Repository:** https://github.com/vedhavyasdavuluri0807/VEDH-AI

## 1. Project Introduction

VEDH-AI is an open-source, offline artificial intelligence research project built from scratch in Python and PyTorch. All components run locally without pretrained models, pretrained tokenizers, or external AI APIs:

- **Dataset Manager & Streaming Preparation (`training/dataset_manager.py`, `training/prepare_dataset.py`, `training/binary_dataset.py`):** Configurable dataset source registry (`configs/dataset_sources.json`), approval-gated resumable downloads, offline imports, streaming `.txt`/`.jsonl`/`.csv`/`.md`/`.xml.bz2` processing, deduplication, SHA-256 verification, and zero-copy NumPy memory-mapped binary token storage (`.bin`).
- **Custom Byte-Level BPE Tokenizer (`vedh/tokenizer.py`):** Trained strictly on local training partitions with incremental merge-index acceleration, lossless UTF-8 round-trips, and checkpoint vocabulary compatibility verification.
- **Decoder-Only Transformer (`VEDH-7.5M`):** Built from scratch in PyTorch with random initialization (`7,547,911` parameters at `vocab_size=4096`).
- **Reliable Training Engine & Extended Dashboard (`training/train_language.py`, `training/dashboard.py`):** Atomic checkpoint saving, disk space checks, RNG + dataset-position restoration, overflow/NaN guards, token/duration budgets, early stopping, sustained tokens/sec, GPU memory tracking, CSV/JSON exports, and periodic text samples.
- **Language Evaluation & Decision Intelligence (`training/language_eval.py`, `vedh/decision.py`, `vedh/environment.py`, `vedh/memory.py`):** Fixed prompt suite (sentence completion, grammar, story, factual), diversity/repetition metrics, val/test perplexity, and 12 isolated held-out decision scenarios with SQLite episodic logging.

## 2. Architecture Diagram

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
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/TRAINING.md](docs/TRAINING.md).

## 3. Installation Guide (Windows / Offline)

```powershell
git clone https://github.com/vedhavyasdavuluri0807/VEDH-AI.git
cd VEDH-AI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install numpy pytest
.\.venv\Scripts\python.exe main.py info --config configs/default.json
```

## 4. Configuration Profiles

| Profile | Config Path | Vocab | Embed | Layers | Heads | Context | Actual Trainable Params |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smoke Test | `configs/smoke_test.json` | 512 | 64 | 2 | 4 | 64 | 140,551 |
| Lightweight | `configs/lightweight.json` | 2,048 | 128 | 4 | 4 | 256 | 1,101,319 |
| Default (`VEDH-7.5M`) | `configs/default.json` | 4,096 | 256 | 8 | 8 | 512 | 7,547,911 |
| Pilot / Small / Medium / Research | `configs/pilot\|small\|medium\|research.json` | 4,096 | 256 | 8 | 8 | 512 | 7,547,911 (1M / 10M / 50M / 150M token budgets) |

## 5. CLI Commands

| Command | Description |
| --- | --- |
| `python main.py info` | Inspect hardware, PyTorch/CUDA, and exact parameter count. |
| `python main.py list-sources` / `plan-dataset` | Inspect registered dataset sources, licenses, sizes, and free disk space. |
| `python main.py acquire-dataset` / `storage-report` | Import offline data or download approved sources (`--approve`) and audit cache usage. |
| `python main.py prepare-dataset` / `write-binary` | Clean, deduplicate, split (`--streaming`), and write memory-mapped `.bin` token files (`--binary`). |
| `python main.py verify-dataset` | Verify prepared `manifest.json` SHA-256 checksums and zero split overlap. |
| `python main.py train-tokenizer` | Train BPE tokenizer strictly on the training partition. |
| `python main.py benchmark-tokenizer` | Benchmark vocabulary sizes (`1024`, `2048`, `4096`) on held-out validation text. |
| `python main.py train-language` | Train `VEDH-7.5M` with `--max-steps`, `--max-tokens`, `--max-duration`, `--resume`, and `--dashboard`. |
| `python main.py eval-language` | Run reproducible prompt suite, repetition/diversity, and val/test perplexity evaluation. |
| `python main.py train-decision` | Train decision head with `--backbone-mode frozen\|joint\|reduced_lr`. |
| `python main.py compare-decision` | Compare `frozen`, `joint`, and `reduced_lr` on accuracy, simulation, and language val loss. |
| `python main.py benchmark-hardware` | Benchmark VRAM, throughput, and stability across batch sizes and context lengths. |
| `python main.py dashboard` | Render the latest real training metrics from `logs/language_metrics.json`. |
| `python main.py generate` / `chat` | Sample text or run offline chat (warns if untrained or under-trained). |
| `python main.py simulate` / `evaluate` | Run isolated environment episodes (with SQLite memory) and full evaluation. |
| `python main.py export-safetensors` | Export PyTorch checkpoints to weight-only `.safetensors` + `config.json` (plus optional parity fixture). |

## 6. Rust Runtime & Memory-Efficient Inference (`rust/`)

The Cargo workspace in `rust/` (`vedh-core`, `vedh-tensor`, `vedh-tokenizer`, `vedh-quant`, `vedh-inference`, `vedh-cli`) adds an offline, low-memory runtime compatible with existing PyTorch checkpoints via `export-safetensors`. **Recommended default inference precision:** `INT8` (`.vedhq`).

```powershell
# Export checkpoint to weight-only Safetensors
.\.venv\Scripts\python.exe main.py export-safetensors --checkpoint checkpoints/production/pilot_final.pt --output checkpoints/production/safetensors_f32 --dtype f32

# Quantize to INT8 (default) and benchmark against 10,240 validation tokens (requires WinLibs mingw64\bin on PATH to compile on Windows GNU)
.\target\release\vedh-cli.exe quantize --model-dir checkpoints/production/safetensors_f32 --output-dir checkpoints/production/quant_i8 --format int8
.\target\release\vedh-cli.exe benchmark --model-dir checkpoints/production/quant_i8 --tokenizer checkpoints/production/tokenizer_4096.json --prompt "The sun is" --tokens 32 --runs 5 --val-bin data/processed/simplewiki/val.bin --val-tokens 10240
```

On equivalent weight-only artifacts (`pilot_weights_only.pt`, `32.3 MB` vs `.vedhq` `8.1 MB`) across **10,240 identical validation tokens**, Rust INT8 reduces peak host RSS from `578.09 MB` (PyTorch CPU) to `23.35 MB` (`164.80 tok/s`, **24.8x lower RAM**), loads in `7.26 ms` (**17.5x faster**), and preserves exact validation perplexity (`865.90` vs FP32 `865.96`). See [docs/RUST_RUNTIME.md](docs/RUST_RUNTIME.md), [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/DEPENDENCY_AUDIT.md](docs/DEPENDENCY_AUDIT.md), [CONTRIBUTING.md](CONTRIBUTING.md), and [SECURITY.md](SECURITY.md) for Windows build prerequisites, preflight launcher (`scripts/train_vedh.ps1`), CUDA OOM/checkpoint recovery verification, security audits, and PR/CI governance.

## 7. Actual Measured Benchmarks (RTX 3050 6 GB, PyTorch `2.14.1+cu126`)

### Hardware Readiness (`VEDH-7.5M`, 7,547,911 params, CUDA FP16)

| Batch Size | Context | Tokens/Step | Mean Step (ms) | Throughput (tok/s) | Peak GPU VRAM (MB) | Est. 50M Tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 128 | 512 | 27.03 | 18,943.6 | 213.19 | 0.733 h |
| 8 | 128 | 1,024 | 26.88 | 38,088.2 | 308.14 | 0.365 h |
| 16 | 128 | 2,048 | 36.78 | 55,675.8 | 499.91 | 0.249 h |
| 4 | 256 | 1,024 | 27.60 | 37,100.1 | 365.89 | 0.374 h |
| 8 | 256 | 2,048 | 49.29 | 41,546.2 | 616.41 | 0.334 h |
| 16 | 256 | 4,096 | 85.81 | 47,734.7 | 1,102.21 | 0.291 h |
| 4 | 512 | 2,048 | 68.27 | 29,999.2 | 841.91 | 0.463 h |
| 8 | 512 | 4,096 | 128.29 | 31,928.1 | 1,551.71 | 0.435 h |
| 16 | 512 | 8,192 | 247.02 | 33,163.7 | 2,983.30 | 0.419 h |

Recommended safe config for Windows RTX 3050 6 GB: `context_length=512`, `batch_size=8` (with `gradient_accumulation_steps=4`, `1,551.71 MB` VRAM) or `batch_size=16` (`gradient_accumulation_steps=2`, `2,983.30 MB` VRAM) using `mixed_precision=true`.

### Decision Strategy Comparison (`VEDH-7.5M`, 25 epochs, 12 train / 6 held-out scenarios)

| Backbone Mode | Train Acc | Held-Out Decision Acc | Sim Task Success | LM Val Loss Before -> After |
| --- | ---: | ---: | ---: | ---: |
| `frozen` | 98.68% | 75.00% | 50.00% (`3/6`) | `6.3292 -> 6.3292` (`+0.0000`) |
| `joint` | 100.00% | 90.62% | 66.67% (`4/6`) | `6.3292 -> 6.7882` (`+0.4589`) |
| `reduced_lr` | 100.00% | 84.38% | 33.33% (`2/6`) | `6.3292 -> 6.5806` (`+0.2513`) |

## 8. Dataset Licensing & Limitations

- Only train on locally owned or permissively licensed datasets (`data/raw/` and `data/processed/` are gitignored).
- `data/examples/` is a small original demonstration corpus (`dataset_tier: "demonstration"`), not a production pretraining dataset.
- SQLite `EpisodicMemory` (`modifies_weights=False`) logs history only and does not update neural weights.
- VEDH-AI makes no claims of consciousness, AGI, or human-level intelligence.

## 9. License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE).

Training readiness measurements and commands are in docs/BENCHMARKS.md and docs/TRAINING_GUIDE.md. Milestone 3 remains in progress.
