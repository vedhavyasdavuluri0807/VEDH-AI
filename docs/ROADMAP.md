# VEDH-AI Roadmap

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

## Planned Future Phases (Pending Review)
- **Phase 3 — Full-Scale Offline Pretraining:** Pretrain `VEDH-7.5M` on a curated, permissively licensed multi-million-token local corpus once approved.
- **Phase 4 — Reinforcement Learning in Simulation:** Use `SimulatedEnvironment` `reset()` / `step()` interfaces for policy optimization without external access.
