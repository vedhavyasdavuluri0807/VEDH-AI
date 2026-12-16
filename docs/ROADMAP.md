# VEDH-AI Roadmap

## 16 December 2026 – Dataset milestone

Implemented locally and tested on synthetic data. See [pipeline](DATASET_PIPELINE.md), [measurements](HARDWARE_REQUIREMENTS.md), [tracker](progress.json) and [recovery](GIT_RECOVERY.md). The release gate remains blocked on [dependency upgrades](DEPENDENCY_AUDIT.md), clean CI and independent review. Next, validate Candle 0.11.1 in an isolated build, verify model parity and rerun both audits before planning an approved corpus pilot.

## Phase 1: Neural Intelligence Foundation (Completed — v0.1.0)
- Custom byte-level BPE tokenizer trained from scratch on local corpora.
- Decoder-only Transformer built in PyTorch with random initialization.
- Local training engine with leak-free document splitting, mixed precision, gradient accumulation, and checkpointing.
- Trainable decision head over 7 structured actions (`OBSERVE`, `ANALYZE`, `PLAN`, `RESPOND`, `ASK`, `WAIT`, `STOP`).
- Controlled in-memory simulated environment and SQLite episodic memory store.

## Phase 2: Language Intelligence and Training (Completed — v0.2.0)
- Corrected default model identity to **`VEDH-7.5M`** (`7,547,911` actual trainable parameters) while preserving Phase 1 checkpoint compatibility.
- Modular dataset preparation engine (`.txt`, `.jsonl`, `.csv`, `.md`) with Unicode normalization, deduplication, quality filtering, train/val/test isolation, provenance, license metadata, and SHA-256 manifest verification.
- Enhanced language training with token/duration budgets, early stopping, graceful interruption/recovery, throughput & GPU memory tracking, CSV/JSON exports, and terminal dashboard.
- Train-split-only tokenizer benchmarking (`1024`, `2048`, `4096`) and RTX 3050 6 GB hardware readiness benchmarks.
- Expanded isolated decision scenarios (`12` train / `6` held-out) and empirical comparison of `frozen`, `joint`, and `reduced_lr` backbone modes.

## Phase 3: Dataset Engineering and Neural Pretraining (Completed — v0.3.0)
- Configurable dataset source registry (`configs/dataset_sources.json`), approval-gated resumable downloads, offline imports, and cache storage reporting.
- Streaming `.txt`/`.jsonl`/`.csv`/`.md`/`.xml.bz2` preparation and memory-mapped `uint16`/`uint32` `.bin` token datasets.
- Incremental BPE tokenizer acceleration and strict checkpoint vocabulary compatibility verification.
- Four pretraining profiles (`configs/pilot.json`, `small.json`, `medium.json`, `research.json`) targeting 1M, 10M, 50M, and 150M tokens.
- Atomic checkpoints, disk checks, RNG + dataset position restoration, and extended training dashboard.
- Reproducible language evaluation suite and expanded 12-scenario held-out decision evaluation.

## Pending User Approval
- Production dataset preparation/pretraining (Experiments A: 1M, B: 10M, C: 50M tokens in `configs/pretraining_experiments.json`).

## Milestone 3 progress (16 December 2026)

- **Completed functionally:**
  - Upgraded `filelock` (`4.6.1`), `setuptools` (`84.2.1`), `candle-core` (`0.11.1` pulling `zip 9.9.0`), and `safetensors` (`0.8.0`); resolved all `40` previously audited CVEs (`pip-audit` + `cargo audit` verified).
  - Implemented CUDA OOM auto-recovery with micro-batch halving, accumulation adjustment, interrupted sample replay, optimizer-state preservation, and `gradient_checkpointing` fallback, plus fixed `LambdaLR` resume LR sync (`0.000000e+00` diff on 50+50 vs 100 CUDA steps).
  - Executed sustained 30-step RTX 3050 benchmarks (`FP32`/`FP16`/`BF16`), calibrated `configs/pretraining_experiments.json`, verified `vedh-data` (`20,174.8 docs/s`), evaluated `pilot_final.pt` across `FP32`/`INT8`/`INT4`, and added `scripts/train_vedh.ps1`.
- **Remaining security gate items:** `torch 2.14.1+cu126` carries `GHSA-v32g-mr63-3j83` (no `2.15.0+cu*` CUDA wheel published on `cu126`/`cu128`/`cu130` yet) and `paste 1.0.15` (`RUSTSEC-2024-0436`) remains a compile-time unmaintained warning via `candle-core 0.11.1`. See [DEPENDENCY_AUDIT.md](DEPENDENCY_AUDIT.md). No production training or GitHub push/merge executed without approval.
