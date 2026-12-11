# VEDH-AI Roadmap

## Phase 1: Neural Intelligence Foundation (Current — v0.1.0)
- Custom byte-level BPE tokenizer trained from scratch on local corpora.
- Decoder-only Transformer (`VEDH-10M` default architecture) built in PyTorch with random initialization.
- Local training engine with leak-free document splitting, mixed precision, gradient accumulation, and checkpointing.
- Trainable decision head over 7 structured actions (`OBSERVE`, `ANALYZE`, `PLAN`, `RESPOND`, `ASK`, `WAIT`, `STOP`).
- Controlled in-memory simulated environment with held-out evaluation scenarios.
- Local SQLite episodic memory store (strictly separated from weight updates).
- CLI, pytest unit tests, and end-to-end smoke verification.

## Planned Future Phases (Pending Review)
- **Phase 2 — Curated Offline Pretraining Corpus**: Assemble clean, permissively licensed local corpora and scale pretraining of `VEDH-10M` with throughput/loss tracking.
- **Phase 3 — Reinforcement Learning in Simulation**: Use the existing `reset()` / `step()` environment interfaces for policy-gradient / actor-critic optimization on multi-step simulated tasks.
- **Phase 4 — Structured Retrieval & Long-Context Memory**: Index SQLite episodic memory with learned retrieval representations for multi-episode reasoning inside controlled sandboxes.

