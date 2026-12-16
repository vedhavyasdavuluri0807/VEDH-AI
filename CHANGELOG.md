# Changelog

## Unreleased • 16 December 2026

- Corrected Windows process memory measurement and CI handling of empty placeholders.
- Added the vedh-data Rust worker, embedded Python adapter, SQLite recovery, deterministic splits and v1 JSONL manifest.
- Verified the synthetic BPE, memory-mapped binary and CPU training path. Added a repeatable benchmark and provenance guidance.
- Raised Python dependency floors. Security audits and the Candle upgrade remain unresolved.

- Added CUDA verification, training benchmarks, estimates and synthetic runtime parity scripts. Added tokenizer vocabulary validation and nested template/table removal. Cleared incomplete gradients before propagating OOM. Production OOM replay remains pending.
