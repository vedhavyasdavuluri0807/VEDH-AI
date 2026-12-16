# VEDH-AI Roadmap

## 16 December 2026 – Dataset milestone

Implemented locally and tested on synthetic data. See [pipeline](DATASET_PIPELINE.md), [measurements](HARDWARE_REQUIREMENTS.md), [tracker](progress.json) and [recovery](GIT_RECOVERY.md). The release gate remains blocked on [dependency upgrades](DEPENDENCY_AUDIT.md), clean CI and independent review. Next, validate Candle 0.11.1 in an isolated build, verify model parity and rerun both audits before planning an approved corpus pilot.

## Phase 1: Neural Intelligence Foundation (Completed — v0.1.0)
- Custom byte-level BPE tokenizer trained from scratch on local corpora.
- Decoder-only Transformer built in PyTorch with random initialization.
- Local training engine with leak-free document splitting, mixed precision, gradient accumulation, and checkpointing.
- Trainable decision head over 7 structured actions (`OBSERVE`, `ANALYZE`, `PLAN`, `RESPOND`, `ASK`, `WAIT`, `STOP`).
- Controlled in-memory simulated environment and SQLite episodic memory store.

## Phase 2: Language Intelligence and Training (Current — v0.2.0)
- Corrected default model identity to **`VEDH-7.5M`** (`7,547,911` actual trainable parameters) while preserving Phase 1 checkpoint compatibility.
- Modular dataset preparation engine (`.txt`, `.jsonl`, `.csv`, `.md`) with Unicode normalization, deduplication, quality filtering, train/val/test isolation, provenance, license metadata, and SHA-256 manifest verification.
- Enhanced language training with token/duration budgets, early stopping, graceful interruption/recovery, throughput & GPU memory tracking, CSV/JSON exports, and terminal dashboard.
- Train-split-only tokenizer benchmarking (`1024`, `2048`, `4096`) and RTX 3050 6 GB hardware readiness benchmarks.
- Expanded isolated decision scenarios (`12` train / `6` held-out) and empirical comparison of `frozen`, `joint`, and `reduced_lr` backbone modes.

## Phase 3: Dataset Engineering and Neural Pretraining (Current — v0.3.0)
- Configurable dataset source registry (`configs/dataset_sources.json`), approval-gated resumable downloads, offline imports, and cache storage reporting.
- Streaming `.txt`/`.jsonl`/`.csv`/`.md`/`.xml.bz2` preparation and memory-mapped `uint16`/`uint32` `.bin` token datasets.
- Incremental BPE tokenizer acceleration and strict checkpoint vocabulary compatibility verification.
- Four pretraining profiles (`configs/pilot.json`, `small.json`, `medium.json`, `research.json`) targeting 1M, 10M, 50M, and 150M tokens.
- Atomic checkpoints, disk checks, RNG + dataset position restoration, and extended training dashboard.
- Reproducible language evaluation suite and expanded 12-scenario held-out decision evaluation.

## Pending User Approval
- Dataset acquisition (recommended: `simple_wikipedia` 362 MB dump or `tinystories` 1.92 GB) and Pilot (1M tokens) -> Small (10M) -> Medium (50M) -> Research (150M) pretraining.

## 16 December 2026 - Runtime readiness
Blocked on dependency audits and remote verification. See [audit](RUNTIME_AUDIT.md) and [tracker](progress.json). Local tests passed (22 Python, 7 Rust). No push or merge.

## Milestone 3 progress

CUDA benchmarks and runtime parity passed. See BENCHMARKS.md and TRAINING_GUIDE.md. Security upgrade, automatic OOM replay and CUDA checkpoint equivalence remain open. No production training is authorized by these results.
