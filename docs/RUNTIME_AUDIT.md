# Runtime readiness audit | 16 December 2026

Baseline 9623c4b on feature/rust-runtime. PR #1 merged. PR #2 closed unmerged.
Remote branches include main, develop, dev/data, dev/architecture,
feature/production-training and feature/rust-runtime. Local tracking refs omit dev/data.
Git denied creation of feature/runtime-ci. Preserve changes as a local review draft.

## Proposed PR - Fix Windows memory measurement and CI artifact checks

Windows 11 target, Python 3.12.10, Cargo 1.99.1, RTX 3050 detected.
Four Python failures became passes after declaring pointer-sized process handles.
A standalone RSS sample after training imports was 494.51 MiB, not a training peak.
Run python -m pytest -q and python scripts/check_repository.py from the repository root.
The scan covers tracked working files. CI must include the new script and tests.
The four exact .gitkeep paths accept empty or single-newline files only.
Rust formatting, strict all-target Clippy, seven tests and release build passed locally.
Use cargo test --workspace --locked --offline with a populated Cargo cache.

## Release gates

[Run 49588322625](https://github.com/vedhavyasdavuluri0807/VEDH-AI/actions/runs/49588322625)
failed hygiene and both dependency audits. Python tests used the existing filelock 4.2.4.
Install requirements in a clean environment, run pip check and pip-audit, then rerun tests.
The configured installer could not resolve 4.3.0 locally. Candle 0.8.4 brings zip 1.3.1.
Test a compatible Candle upgrade resolving zip >=9.0.5 per the run, regenerate Cargo.lock,
verify tensor parity and rerun RustSec. Only the old pair was cached. Keep audits mandatory.

Protection unverified. In GitHub Settings > Rules > Rulesets create an active branch
ruleset targeting main and develop, no bypass. Restrict deletions, block force pushes,
require a pull request with one independent approval, dismiss stale approvals and
require conversation resolution. Require all three checks by their workflow names
(Python Tests & Dependency Audit, Rust Format, Clippy, Tests & Release Build,
Repo Hygiene, Dataset & Credential Scan). Verify on a fresh PR before merging.

## Next milestones

1. Resolve audits and verify Linux CI. Add Windows coverage for the handle regression.
2. Compare Rust streaming normalization and deduplication against Python synthetic fixtures.
3. Verify deterministic split isolation and BPE parity before CUDA smoke training.
No production data, model quality, CUDA memory budget or full source security review was validated.
