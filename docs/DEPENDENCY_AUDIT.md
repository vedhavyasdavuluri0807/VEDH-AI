# Dependency Security Audit — Milestone 3 (16 December 2026)

## Executive Summary

All **40 previously reported CVE IDs** (`30` in `filelock`, `3` in `setuptools`, `7` in `zip`) have been **resolved and verified** with live `pip-audit` and `cargo audit` runs after upgrading dependencies and regenerating `Cargo.lock`:

| Component | Before | After | Resolution & Status |
| --- | --- | --- | --- |
| Python `filelock` | `4.2.4` | **`4.6.1`** | Resolved all `30` `CVE-2026-1443xx` advisories (patched `>= 4.3.0`). |
| Python `setuptools` | `78.1.0` | **`84.2.1`** | Resolved `PYSEC-2025-49`, `PYSEC-2026-3447`, `GHSA-xmj3-9gf7-h52w` (patched `>= 84.1.0`). |
| Rust `candle-core` / `zip` | `0.8.4` / `zip 1.3.1` | **`0.11.1` / `zip 9.9.0`** | Resolved all `7` `zip` CVEs (`RUSTSEC-2025-0168`, `RUSTSEC-2026-0367`, `0368`, `0369`, `0429`, `0545`, `0548`). Also aligned `safetensors = "0.8"`. |
| Rust `paste` | `1.0.15` | `1.0.15` | Allowed upstream maintenance warning (`RUSTSEC-2024-0436` via `gemm 0.19.0` / `tokenizers 0.23.2`, compile-time proc-macro; no upstream fix). |
| Python `torch` (CUDA) | `2.14.1+cu126` | `2.14.1+cu126` | Skipped by `pip-audit` (`+cu126` local tag absent on PyPI). Upstream `2.14.1` carries **`GHSA-v32g-mr63-3j83`** (High: `torch.load(weights_only=True)` arbitrary file read via `traceback.FrameSummary`, fixed in `2.15.0`). PyPI has CPU `2.15.0`/`2.15.0+cpu`, while official `cu126`/`cu128`/`cu130` CUDA indexes currently stop at `2.14.1+cu126` / `2.14.1+cu130` / `2.11.0+cu128`. |

## Live Audit Outputs

### Python (`pip check` & `pip-audit`)

```text
No broken requirements found.
No known vulnerabilities found
Name  Skip Reason
----- ---------------------------------------------------------------------------
torch Dependency not found on PyPI and could not be audited: torch (2.14.1+cu126)
```

### Rust (`cargo audit`, `1651` RustSec advisories, `199` crates scanned)

```text
Crate:     paste
Version:   1.0.15
Warning:   unmaintained
Title:     paste - no longer maintained
Date:      2024-10-07
ID:        RUSTSEC-2024-0436
URL:       https://rustsec.org/advisories/RUSTSEC-2024-0436
Solution:  No fixed upgrade is available!

warning: 1 allowed warning found
```

## Candle `0.11.1` Post-Upgrade Verification

Upgrading `candle-core` from `0.8.4` to `0.11.1` (and deduplicating `safetensors` to `0.8.0`) compiled with zero warnings (`cargo clippy --all-targets -- -D warnings`), passed all `8` Rust tests, and improved/preserved exact numerical parity on `checkpoints/production/pilot_final.pt`:

| Parity Check | Before (`0.8.4`) | After (`0.11.1`) | Result |
| --- | ---: | ---: | --- |
| Candle F32 vs Python F32 (`max_abs_diff`) | `2.15e-6` | **`1.91e-6`** | `argmax_match = true` (`id=266`), `cos = 1.0` |
| KV-Cache F32 vs Python F32 (`max_abs_diff`) | `1.91e-6` | **`1.91e-6`** | `argmax_match = true` (`id=266`), `cos = 1.0` |
| Decision Head F32 vs Python (`max_abs_diff`) | `4.47e-8` | **`4.47e-8`** | `argmax_match = true` (`id=2`), `cos = 1.0` |
| INT8 `.vedhq` vs Python (`cosine_similarity`) | `0.999998` | **`0.999998`** | `argmax_match = true` (`id=266`) |
| INT4 `.vedhq4` vs Python (`cosine_similarity`) | `0.999632` | **`0.999632`** | `argmax_match = true` (`id=266`) |
| 16-token greedy + `4/4` tokenizer cases | Exact | **Exact** | Pass |

## Security Gate Status

- **Resolved:** All `40` previously audited CVEs (`filelock`, `setuptools`, `zip`) are patched and verified via `pip-audit` and `cargo audit`.
- **Remaining / Unresolved Gate Conditions:**
  1. `torch 2.14.1+cu126` is skipped by `pip-audit` (`+cu126` local suffix) and upstream `2.14.1` is affected by **`GHSA-v32g-mr63-3j83`** (patched in `2.15.0`; no Windows `2.15.0+cu*` wheel published on `cu126`/`cu128`/`cu130` yet). **Mitigation:** strictly offline workspace, load only locally trained/SHA-256-verified checkpoints, and share/deploy models via weight-only `.safetensors` or `.vedhq` archives.
  2. `paste 1.0.15` (`RUSTSEC-2024-0436`) remains a compile-time transitive maintenance warning via `candle-core 0.11.1` (`gemm 0.19.0`, `tokenizers 0.23.2`); zero runtime CVE risk.
- **Conclusion:** Per Milestone 3 security policy, **full formal security clearance remains conditional / pending** until a `torch >= 2.15.0` CUDA wheel resolves `GHSA-v32g-mr63-3j83` cleanly under `pip-audit`.
