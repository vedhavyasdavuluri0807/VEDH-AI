# Training Readiness & Reliability Guide (16 December 2026)

The baseline `VEDH-7.5M` architecture (`7,547,911` trainable parameters, `4096` byte-level BPE vocabulary, context length `512`) is verified on Windows 11 with **NVIDIA GeForce RTX 3050 (6 GiB VRAM, compute capability `8.6`, driver `621.47`)** and `torch 2.14.1+cu126`.

## 1. Windows Training Launcher (`scripts/train_vedh.ps1`)

Use [scripts/train_vedh.ps1](file:///c:/Users/davul/VEDH-AI/scripts/train_vedh.ps1) as the standard preflight launcher:

```powershell
# Preflight + configuration summary (no training started, no dataset downloads)
.\scripts\train_vedh.ps1 -Mode dry-run -Experiment A -ConfigPath configs/pilot.json

# Bounded synthetic CUDA smoke test in temp storage
.\scripts\train_vedh.ps1 -Mode smoke

# Real training / resume (requires pre-verified local manifest, tokenizer, -ConfirmRealTraining, and YES prompt)
.\scripts\train_vedh.ps1 -Mode train -Experiment A -ConfigPath configs/pilot.json `
  -DatasetPath data/processed/simplewiki/manifest.json `
  -TokenizerPath checkpoints/production/tokenizer_4096.json `
  -ConfirmRealTraining
```

Preflight enforces: `.venv` + PyTorch + CUDA availability, RAM/VRAM/disk capacity, `pip check` (optional live `-RunSecurityAudit`), manifest SHA-256 validation, tokenizer-checkpoint compatibility, duration/storage estimation from `configs/pretraining_experiments.json`, and explicit human confirmation before any real run.

## 2. CUDA Training Reliability Features (`training/train_language.py`)

- **Automatic CUDA OOM Recovery & Interrupted Sample Replay:** Before moving tensors to GPU, each optimizer step collects its logical step batch `(step_x, step_y, step_m)` on CPU. If CUDA `OutOfMemoryError` occurs (even mid-gradient-accumulation), incomplete gradients are cleared (`optimizer.zero_grad(set_to_none=True)` + `torch.cuda.empty_cache()`), optimizer/scheduler/scaler states remain untouched, `micro_batch` halves (`B -> max(1, B // 2)`), `gradient_accumulation` adjusts (`ceil(N / new_mb)`), and **all samples of the interrupted step are replayed from index 0** with token-weighted loss (`chunk_tokens / step_tokens`). If OOM persists at `micro_batch=1`, gradient checkpointing activates automatically as a second-tier fallback.
- **Multi-Precision AMP (`fp32`, `fp16`, `bf16`):** Selectable via `training.amp_dtype` in `TrainingConfig` (`GradScaler` auto-enabled for `fp16`, disabled for `bf16` and `fp32`).
- **Gradient Checkpointing:** Supported in `VEDHModel.encode_hidden(..., gradient_checkpointing=True)` via `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`. At `ctx=512, mb=4, acc=2, fp16`, checkpointing cuts peak allocated VRAM `3.0x` (`868.45 -> 289.45 MiB`).
- **Exact Final Token Budget Cap:** `_cap_step_batch_to_remaining_tokens` trims/masks trailing tokens on the final step so `tokens_processed` never silently overshoots `max_tokens`.
- **Atomic Checkpoint Saving & Exact Recovery:** Writes `.tmp` + size check + `os.replace`, and restores model, AdamW state, `LambdaLR` (explicitly re-syncing `optimizer.param_groups[*]["lr"]` to `scheduler.get_last_lr()` after `LambdaLR.__init__`), `GradScaler`, `python`/`numpy`/`torch`/`cuda` RNG states, epoch, `batch_in_epoch`, and adapted OOM micro-batch settings.

## 3. Verified Recovery & Fault-Injection Results (`tests/test_cuda_training_reliability.py`)

1. **Fault-injected CUDA OOM recovery (`micro_batch 4 -> 2 -> 1`, mid-accumulation replay, `dropout=0.0`):** `oom_recoveries=2`, `effective_batch_size=4` preserved, `tokens_processed` identical to uninterrupted baseline, max parameter diff `< 1e-5`, validation loss diff `< 1e-5`, plus verified automatic fallback to `gradient_checkpointing=True` at `micro_batch=1`.
2. **Checkpoint recovery (`100` uninterrupted CUDA FP16 steps vs `50` steps -> save -> fresh subprocess restart -> `50` steps):**
   - `max_param_diff = 0.000000e+00`
   - `max_exp_avg_diff = 0.000000e+00`
   - `train_loss_diff = 0.000000e+00`
   - `val_loss_diff = 0.000000e+00`
   - Exact match across `scheduler_state_dict`, `scaler_state_dict`, `torch`/`cuda` RNG states, `epoch`, `batch_in_epoch`, and `tokens_processed`.

## 4. Recommended RTX 3050 6 GB Configuration & Experiments A / B / C

- **Fastest stable under-4.5 GiB config:** `fp16`, `context_length=512`, `micro_batch=16`, `gradient_accumulation=1` (`32,201.35 tok/s`, `3.93 opt steps/s`, `2,983.31 MiB` allocated, `3,068.0 MiB` reserved, `4,083.5 MiB` total GPU used, `1,576.67 MiB` RAM).
- **Recommended conservative daily default (maximum headroom at 98.3% speed):** `fp16`, `context_length=512`, `micro_batch=8`, `gradient_accumulation=2` (`31,640.56 tok/s`, `1,580.25 MiB` allocated, `1,606.0 MiB` reserved, `2,621.5 MiB` total GPU used, `58.03°C` peak).
- Experiment estimates (`configs/pretraining_experiments.json`, compute-only estimates based on `32,201.35 tok/s`, excluding validation/checkpoint I/O):
  - **Experiment A (1M tokens):** `123` steps, `~0.52 min` (`31.05 s`) compute, `>= 387.14 MiB` storage.
  - **Experiment B (10M tokens):** `1,221` steps, `~5.18 min` (`310.55 s`) compute, `>= 387.14 MiB` storage.
  - **Experiment C (50M tokens):** `6,104` steps, `~25.88 min` (`1,552.73 s`) compute, `>= 387.14 MiB` storage.
