# VEDH-AI Training Guide

## Configurations

Three JSON profiles are provided in `configs/`:

- `configs/smoke_test.json`: Tiny model (`vocab_size=512`, `embed_dim=64`, `num_layers=2`, `num_heads=4`, `context_length=64`) for rapid CPU/GPU verification (`140,551` params).
- `configs/lightweight.json`: Reduced footprint (`vocab_size=2048`, `embed_dim=128`, `num_layers=4`, `num_heads=4`, `context_length=256`) for low-VRAM or CPU systems (`1,101,319` params).
- `configs/default.json`: **`VEDH-7.5M`** (`vocab_size=4096`, `embed_dim=256`, `num_layers=8`, `num_heads=8`, `context_length=512`, `ffn_dim=1024`), `7,547,911` trainable parameters configured with mixed precision (`fp16`) and gradient accumulation for 6 GB VRAM GPUs.

## Phase 2 Training Workflow

### 1. Prepare and Verify a Local Dataset

```powershell
.\.venv\Scripts\python.exe main.py prepare-dataset --input data/examples/demo_corpus --output data/processed/demo --tier demonstration --license Apache-2.0
.\.venv\Scripts\python.exe main.py verify-dataset --manifest data/processed/demo/manifest.json
```

Supports `.txt`, `.jsonl`, `.csv`, and `.md` inputs with Unicode NFC normalization, exact SHA-256 deduplication, shingle near-duplicate filtering, quality filtering, document-level `train`/`val`/`test` splits, license metadata, and SHA-256 manifest verification.

> **Demonstration vs. Production:** `data/examples/` and `data/processed/demo` are small demonstration corpora (`dataset_tier: "demonstration"`) for pipeline validation only. Production pretraining of `VEDH-7.5M` requires a permissively licensed local corpus of ~50M–150M tokens.

### 2. Train and Benchmark the Custom Tokenizer (Train-Split Only)

```powershell
.\.venv\Scripts\python.exe main.py train-tokenizer --config configs/default.json --dataset data/processed/demo/manifest.json
.\.venv\Scripts\python.exe main.py benchmark-tokenizer --config configs/default.json --dataset data/processed/demo/manifest.json --vocab-sizes 1024,2048,4096
```

### 3. Verify Hardware Readiness

```powershell
.\.venv\Scripts\python.exe main.py benchmark-hardware --config configs/default.json --batch-sizes 4,8,16 --context-lengths 128,256,512
```

### 4. Train the Language Model

```powershell
.\.venv\Scripts\python.exe main.py train-language --config configs/default.json --dataset data/processed/demo/manifest.json --dashboard
```

Features:
- Configurable step limit (`--max-steps`), token budget (`--max-tokens`), and duration (`--max-duration`).
- Early stopping on validation loss (`early_stopping_patience`), best checkpoint saving (`checkpoints/language_best.pt`), and graceful `Ctrl+C` interruption + `--resume`.
- Real-time terminal dashboard and CSV/JSON exports (`logs/language_metrics.csv`, `logs/language_metrics.json`).

### 5. Train & Compare Decision Strategies

```powershell
.\.venv\Scripts\python.exe main.py train-decision --config configs/default.json --checkpoint checkpoints/language_best.pt --backbone-mode frozen
.\.venv\Scripts\python.exe main.py compare-decision --config configs/default.json --checkpoint checkpoints/language_best.pt --dataset data/processed/demo/manifest.json
```
