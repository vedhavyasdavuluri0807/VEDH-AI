# Contributing to VEDH-AI

Thank you for contributing to VEDH-AI! This repository maintains strict architectural, dataset licensing, and offline reproducibility standards.

## Branching & Pull Request Workflow

- **`main`**: Protected release branch. No direct pushes. Receives merges only from verified `develop` releases via Pull Request.
- **`develop`**: Integration branch for verified features. No direct pushes.
- **Role & Feature Branches**:
  - `dev/architecture`: Core neural network architecture, tokenizer, training engine, and Rust inference runtime.
  - `dev/data`: Dataset management, preparation pipelines, corpus curation, and licensing manifests.
  - `feature/<topic>`: Focused short-lived branches created from `develop` (e.g. `feature/rust-runtime`).

### Mandatory Review & Approval Rules

1. **No direct pushes** or force-pushes to `main` or `develop`.
2. **All changes must enter via Pull Request** targeting `develop` (or `main` from `develop`).
3. **Independent human review:** At least **one independent human approval** is required before merging any PR.
4. **Automated CI gate:** All checks in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) must pass:
   - `pytest -v` (CPU-only compatible, zero private dataset/checkpoint dependencies)
   - `cargo fmt --check`
   - `cargo clippy --all-targets -- -D warnings`
   - `cargo test`
   - `cargo build --release`
   - Python (`pip-audit`) and Rust (`rustsec/audit-check`) dependency security audits
   - Repository hygiene & credential/dataset/large-binary leak checks

## Core Research Principles

- **Train from scratch:** Do not introduce pretrained weights, pretrained tokenizers, or external AI APIs (`GPT`, `Gemma`, `Llama`, `Ollama`, etc.).
- **Offline first:** Training and inference must work 100% offline. Any dataset download scripts must remain approval-gated and verify license/attribution metadata plus SHA-256 checksums.
- **Honest reporting:** Never fabricate benchmarks or loss numbers; report exact commands, hardware, and evaluation boundaries.

## Dataset Licensing & Storage Requirements

- Only train on locally owned, public-domain, or clearly permissive/attribution-compliant datasets (such as CC BY-SA / Apache 2.0 / MIT).
- Never commit raw downloads (`data/raw/`), prepared shards or `.bin` files (`data/processed/`), model checkpoints (`checkpoints/`, `*.pt`, `*.safetensors`, `*.vedhq`, `*.vedhq4`), SQLite memory databases, logs, or virtual environments to Git.
- Any small synthetic fixtures added for CI or unit tests must live in temp directories or tiny original files under `data/examples/` and remain under repository size limits (`< 5 MiB`).

## Local Pre-PR Verification

```powershell
# Python tests
.\.venv\Scripts\python.exe -m pytest -v

# Rust workspace (on Windows GNU, ensure WinLibs mingw64\bin is on PATH)
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```
