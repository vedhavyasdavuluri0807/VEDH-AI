# VEDH-AI Training Guide

## Configurations

Three JSON profiles are provided in `configs/`:

- `configs/smoke_test.json`: Tiny model (`vocab_size=512`, `embed_dim=64`, `num_layers=2`, `num_heads=4`, `context_length=64`) for rapid CPU/GPU verification.
- `configs/lightweight.json`: Reduced footprint (`vocab_size=2048`, `embed_dim=128`, `num_layers=4`, `num_heads=4`, `context_length=256`) for low-VRAM or CPU systems.
- `configs/default.json`: `VEDH-10M` (`vocab_size=4096`, `embed_dim=256`, `num_layers=8`, `num_heads=8`, `context_length=512`, `ffn_dim=1024`), configured with mixed precision (`fp16`) and gradient accumulation for 6 GB VRAM GPUs.

## Training Pipeline

### 1. Train the Custom Tokenizer

```powershell
python main.py train-tokenizer --config configs/default.json --dataset data/examples/corpus.txt
```

Supported dataset formats: `.txt` (paragraph/line delimited) and `.jsonl` (`text`, `content`, or `prompt` + `completion`).

### 2. Train the Language Model

```powershell
python main.py train-language --config configs/default.json --dataset data/examples/corpus.txt
```

Key guarantees:
- Documents are split into train and validation sets **before** tokenization streaming/packing to prevent document leakage.
- Decoupled AdamW weight decay (excluding biases and LayerNorm weights).
- Warmup + cosine learning rate decay, gradient clipping (`1.0`), and gradient accumulation.
- Automatic hardware detection with CUDA `torch.amp` mixed precision and CPU fallback.
- Checkpoints (`checkpoints/language_latest.pt`, `checkpoints/language_best.pt`) support resuming via `--resume`.

### 3. Train the Decision Head Independently

```powershell
python main.py train-decision --config configs/default.json --checkpoint checkpoints/language_latest.pt
```

By default, this trains on synthetic supervised trajectories from `TRAIN_SCENARIOS` and evaluates on unseen `HELD_OUT_SCENARIOS` alongside random and rule-based baselines.

### 4. Evaluate and Simulate

```powershell
python main.py evaluate --config configs/default.json --dataset data/examples/corpus.txt
python main.py simulate --config configs/default.json
```

