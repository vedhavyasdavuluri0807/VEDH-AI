# VEDH-AI Rust Inference Runtime

The `rust/` Cargo workspace provides an offline-first, low-memory inference engine for `VEDH-7.5M` while preserving the entire Python/PyTorch training pipeline. **Proposed default inference precision:** `INT8` (`.vedhq`).

## Workspace Crates

| Crate | Purpose |
| --- | --- |
| `vedh-core` | Config schema (`config.json`), runtime memory/context limits (`RuntimeLimits`), decision action masking, and Win32 process RSS tracking. |
| `vedh-tensor` | `candle-core` device abstraction (`Cpu`, optional `cuda` feature) and memory-mapped Safetensors reader (`MmapSafetensors`). |
| `vedh-tokenizer` | Native `vedh-bpe-v1` byte-level BPE tokenizer matching Python's regex pre-tokenization and merge rules. |
| `vedh-quant` | Symmetric per-row `INT8` (`.vedhq`, default) and group-32 `INT4` (`.vedhq4`) linear weight quantization with `memmap2` archive loading and `rayon` matvec kernels. |
| `vedh-inference` | `VedhInferenceModel`, `KvCache`, `ScratchBuffers`, full-sequence Candle F32 forward pass, incremental KV-cached decode, and decision-head inference. |
| `vedh-cli` | Standalone binary (`vedh-cli`) exposing `info`, `tokenize`, `generate`, `decide`, `quantize`, `verify-parity`, and `benchmark`. |

## Installation & Windows Build Prerequisites

Tested on Windows 11 (`rustc 1.99.1`, `stable-x86_64-pc-windows-gnu`) and targeted in CI (`rustc 1.99.1`).

On Windows GNU toolchains without Visual Studio MSVC, `raw-dylib` crates require a full MinGW `dlltool.exe` (such as WinLibs UCRT `mingw64\bin`) ahead of Rust's bundled self-contained `dlltool`:

```powershell
# Optional if x86_64-pc-windows-gnu raw-dylib linking fails with missing imports:
winget install BrechtSanders.WinLibs.POSIX.UCRT

$wl = "C:\Users\davul\AppData\Local\Microsoft\WinGet\Packages\BrechtSanders.WinLibs.POSIX.UCRT_Microsoft.Winget.Source_8wekyb3d8bbwe\mingw64\bin"
$env:PATH = "$wl;$env:PATH"

cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

The compiled CLI binary is `target/release/vedh-cli.exe`.

## Exporting PyTorch Weights to Safetensors

`training/export_safetensors.py` writes spec-compliant `.safetensors` files directly without requiring third-party Python `safetensors` packages, stripping redundant `causal_mask` buffers and tied `lm_head.weight`:

```powershell
.\.venv\Scripts\python.exe main.py export-safetensors `
  --checkpoint checkpoints/production/pilot_final.pt `
  --output checkpoints/production/safetensors_f32 `
  --dtype f32 `
  --tokenizer checkpoints/production/tokenizer_4096.json `
  --parity-fixture checkpoints/production/parity_fixture.json
```

## Quantization & CLI Usage (`INT8` Default)

```powershell
# Quantize exported F32 Safetensors to INT8 (.vedhq, default) or optional INT4 (.vedhq4)
.\target\release\vedh-cli.exe quantize --model-dir checkpoints/production/safetensors_f32 --output-dir checkpoints/production/quant_i8 --format int8
.\target\release\vedh-cli.exe quantize --model-dir checkpoints/production/safetensors_f32 --output-dir checkpoints/production/quant_i4 --format int4

# Inspect runtime limits and model footprint (e.g., enforces --max-memory-mb against weights + KV cache + scratch)
.\target\release\vedh-cli.exe info --model-dir checkpoints/production/quant_i8 --max-context 128 --max-memory-mb 16

# Generate text offline with KV cache and RuntimeLimits enforcement
.\target\release\vedh-cli.exe generate --model-dir checkpoints/production/quant_i8 --tokenizer checkpoints/production/tokenizer_4096.json --prompt "The sun is" --max-new-tokens 32 --temperature 0.0 --max-context 256 --max-memory-mb 32

# Predict decision action with action masking
.\target\release\vedh-cli.exe decide --model-dir checkpoints/production/quant_i8 --tokenizer checkpoints/production/tokenizer_4096.json --goal "Inspect report" --observation "Report is unread" --available "OBSERVE,ANALYZE,STOP"

# Verify Rust vs Python parity
.\target\release\vedh-cli.exe verify-parity --model-dir checkpoints/production/safetensors_f32 --tokenizer checkpoints/production/tokenizer_4096.json --fixture checkpoints/production/parity_fixture.json --quant-dir checkpoints/production/quant_i8

# Standalone benchmark (load time, peak RSS, TTFT, tokens/sec, and 10,240-token validation perplexity)
.\target\release\vedh-cli.exe benchmark --model-dir checkpoints/production/quant_i8 --tokenizer checkpoints/production/tokenizer_4096.json --prompt "The sun is" --tokens 32 --runs 5 --val-bin data/processed/simplewiki/val.bin --val-tokens 10240
```

## RuntimeLimits Enforcement Verification

`RuntimeLimits` enforces both maximum sequence context (`effective_ctx = min(max_context_length, model.context_length)`) and total estimated/actual runtime memory (`weights + KV cache + scratch buffers` <= `max_memory_mb` MiB) before and after loading weights:

- `vedh-cli info --model-dir checkpoints/production/safetensors_f32 --max-memory-mb 16` -> **rejected** (`exit 1`): `Error: LimitExceeded("Runtime footprint 36.83 MB (weights 28.80 MB + KV 8.00 MB + scratch) exceeds max_memory_mb (16 MB)")`
- `vedh-cli info --model-dir checkpoints/production/quant_i8 --max-memory-mb 16 --max-context 128` -> **accepted** (`exit 0`): `effective_ctx = 128`, `runtime_footprint_bytes = 10,188,088` (`9.72 MiB`), `process_rss_mb = 14.28`
- Both synthetic CI tests and pilot-model integration tests also assert `LimitExceeded` when exceeding `effective_ctx` or `max_memory_mb`.

## Measured Parity Results (`pilot_final.pt`, 7,547,911 params)

Measured via `vedh-cli verify-parity` against `checkpoints/production/parity_fixture.json`:

| Check | Cosine Similarity | Max Abs Diff | Argmax / Exact Match |
| --- | ---: | ---: | --- |
| Tokenizer (`vedh-bpe-v1`) | — | — | `4/4` test strings exact |
| Candle F32 vs Python F32 logits | `1.0` | `2.15e-6` | `true` (`id=266`) |
| Rust KV-Cache F32 vs Python F32 logits | `1.0` | `1.91e-6` | `true` (`id=266`) |
| 16-token greedy generation (Rust vs Python) | — | — | Exact token & text match (`true`) |
| Rust F32 Decision Head vs Python | `1.0` | `4.47e-8` | `true` (`id=2`) |
| Rust INT8 (`.vedhq`) vs Python F32 logits | `0.999998` | `0.009604` | `true` (`id=266`) |
| Rust INT4 (`.vedhq4`) vs Python F32 logits | `0.999632` | `0.150080` | `true` (`id=266`) |

## Measured Benchmark Comparison (Equivalent Artifacts, 10,240 Identical Tokens)

All runtimes were measured in standalone single-precision processes on Windows using:
- **Equivalent weight-only artifacts** (`pilot_weights_only.pt` = `config` + `model_state_dict`, `safetensors_f32/model.safetensors`, `quant_i8/model.vedhq`, `quant_i4/model.vedhq4`) alongside the full training checkpoint (`pilot_final.pt`, which includes optimizer/scheduler states).
- **Identical validation tokens & boundaries:** the first **10,240 target positions** (`40` non-overlapping 256-token target chunks starting at `0, 256, ..., 9984`, loading `10,241` tokens from `data/processed/simplewiki/val.bin`).
- **Generation settings:** prompt `"The sun is"`, `32` greedy tokens, 1 warmup + 5 timed runs.

| Runtime & Precision | Artifact Size | Load Time (ms) | Peak RSS (MB) | Mean TTFT (ms) | Decode (tok/s) | 10,240-tok Val Loss / PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python F32 (full ckpt `pilot_final.pt`, CPU) | `92,235,017 B` (`88.0 MiB`) | `123.40` | `630.67` | `3.53` | `227.96` | `6.763844` / `865.96` |
| Python F32 (weight-only `.pt`, CPU) | `32,321,781 B` (`30.8 MiB`) | `127.06` | `578.09` | `4.19` | `202.99` | `6.763844` / `865.96` |
| Python F32 (weight-only `.pt`, CUDA) | `32,321,781 B` (`30.8 MiB`) | `256.49` | `982.28` (+`70.86 MB` VRAM) | `4.12` | `251.90` | `6.763844` / `865.96` |
| Rust F32 (`model.safetensors`, KV CPU, `candle 0.11.1`) | `30,198,668 B` (`28.8 MiB`) | `28.05` | `65.79` | `31.14` | `159.18` | `6.763844` / `865.96` |
| **Rust INT8 (`.vedhq`, KV CPU — default)** | **`8,070,872 B` (`7.7 MiB`)** | **`7.26`** | **`23.35`** | **`29.84`** | **`164.80`** | **`6.763767` / `865.90`** |
| Rust INT4 (`.vedhq4`, KV CPU) | `5,201,952 B` (`5.0 MiB`) | `3.79` | `20.63` | `34.90` | `140.92` | `6.763395` / `865.58` |

### Generation Quality & Key Observations

- **Exact FP32 perplexity parity:** Across all `10,240` identical validation target positions, Python FP32 and Rust FP32 match to 6 decimal places (`6.763844` loss / `865.96` perplexity).
- **Quantization fidelity (`FP32` vs `INT8` vs `INT4`):**
  - `INT8` introduces zero perplexity degradation (`6.763767` / `865.90` PPL) and matches F32 closely during generation (`temp=0.7, top_k=40, top_p=0.9, seed=42`): identical outputs on `"The sun is"` and `"A computer is"`, and identical first 7 tokens (`" and the the the the a the"`) on `"Water is important because"`.
  - `INT4` stays within `0.00045` loss (`6.763395` / `865.58` PPL), matches F32 on `"The sun is"`, but diverges earlier at token 0 on `"Water is important because"` (`" ("`) and `"A computer is"` (`" of"`) due to larger logit drift (`max_abs_diff = 0.150080`). Note the underlying `pilot` checkpoint only trained on 1M tokens, so all precisions exhibit frequent newline/article repetition.
- **Memory & load wins vs throughput trade-off:** Against equivalent weight-only PyTorch CPU (`578.09 MB` peak RSS, `127.06 ms` load), **Rust INT8** uses **24.8x less peak RAM** (`23.35 MB`), loads **17.5x faster** (`7.26 ms`), and is **4.0x smaller** on disk (`7.7 MiB`), while PyTorch native C++ MKL/CUDA BLAS kernels remain faster on short 32-token decode (`202.99` / `251.90 tok/s`, `< 5 ms` TTFT) than Rust's portable pure-Rust CPU loops (`164.80 tok/s` INT8). Therefore, **INT8 (`.vedhq`)** is recommended as the default Rust inference precision.
