# Security Policy

## Supported Scope

VEDH-AI (`0.4.0`) is an offline local AI research project licensed under Apache License 2.0. Security priorities cover:

- Preventing execution of untrusted commands, arbitrary filesystem writes, or host access during autonomous decision simulation (`SimulatedEnvironment` remains sandboxed in memory).
- Verifying integrity (`SHA-256`) and license provenance of downloaded training corpora via `training/dataset_manager.py`.
- Ensuring zero credentials, API keys, private datasets, or unverified binary weights are committed to source control.
- Keeping Python (`pip-audit`) and Rust (`Cargo.lock` advisory audit) dependencies clean of known vulnerabilities.

## Reporting a Vulnerability or Data Leak

If you discover a security vulnerability, dependency advisory, or accidentally committed secret/dataset artifact:

1. **Do not** open a public issue containing sensitive secrets or exploit payloads.
2. Contact the repository maintainer directly via GitHub security advisories or private email associated with the repository owner.
3. Provide steps to reproduce, affected files/versions, and proposed remediation where possible.

## Safe Development Practices

- Never store credentials, tokens, `.env` files, or private corpus exports inside the repository working tree.
- Avoid `torch.load` on untrusted external `.pt` files; prefer exported weight-only `.safetensors` (`training/export_safetensors.py`) or quantized `.vedhq`/`.vedhq4` archives for offline inference sharing.
- Enforce context and memory bounds via `RuntimeLimits` (`--max-context`, `--max-memory-mb`) when deploying `vedh-cli` on memory-constrained systems.
