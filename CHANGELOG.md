# Changelog

## Unreleased (v0.4.0 Milestone 3) • 16 December 2026

- Upgraded `filelock` (`4.6.1`), `setuptools` (`84.2.1`), `candle-core` (`0.11.1`, pulling `zip 9.9.0`), and aligned `safetensors = "0.8"`, resolving all `40` previously audited CVEs (`pip-audit` & `cargo audit` verified; `torch 2.14.1+cu126` `GHSA-v32g-mr63-3j83` and `paste 1.0.15` `RUSTSEC-2024-0436` documented as unresolved upstream items).
- Added automatic CUDA OOM recovery (micro-batch halving, gradient accumulation scaling, interrupted sample replay, optimizer-state preservation, and automatic `gradient_checkpointing` fallback), selectable `amp_dtype` (`fp32`/`fp16`/`bf16`), and final-step token budget capping.
- Fixed PyTorch `LambdaLR` resume LR desynchronization (`optimizer.param_groups[*]["lr"]` synced via `scheduler.get_last_lr()`), achieving `0.000000e+00` diff across `50+50` subprocess-restarted vs `100`-step uninterrupted CUDA FP16 training.
- Completed sustained 30-step RTX 3050 benchmarks (`FP32`/`FP16`/`BF16`), calibrated `configs/pretraining_experiments.json` (Experiments A/B/C), evaluated `pilot_final.pt` across `FP32`/`INT8`/`INT4`, verified `vedh-data` (`20,174.8 docs/s`), and created Windows preflight launcher `scripts/train_vedh.ps1`.
- Added self-contained synthetic Rust integration tests, Windows RSS pointer-size fix, `RuntimeLimits` footprint enforcement, GitHub Actions CI (`.github/workflows/ci.yml`), and governance documentation (`CONTRIBUTING.md`, `SECURITY.md`, `.github/pull_request_template.md`).
