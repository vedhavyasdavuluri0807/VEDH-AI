# Hardware and measurements

Windows 11 target with 16 GB RAM and an RTX 3050 6 GB. Dataset preparation uses CPU and disk. No VRAM is required. The CUDA training budget has not been validated. Start with two workers and a 128 MiB processing budget. The budget sets batch and SQLite cache sizes, not a hard OS ceiling. Individual record sizes, XML parser buffers, SQLite and interpreter overhead affect actual memory. Use trusted bounded inputs.

Synthetic JSONL release runs on this Windows host, two workers and 128 MiB budget. Wall time includes process startup, input hashing, staging and final split export. Fixture generation is excluded.

| Rows | Input bytes | Seconds | Rows/s | Train | Val | Test | Adapter peak MiB | Worker peak MiB | Launcher peak MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|100000|32588890|4.81|20771|90074|4953|4973|30.91|6.11|4.63|
|500000|163388890|35.66|14023|450056|25177|24767|31.41|6.29|4.24|
|500000 final build|163388890|36.05|13871|450056|25177|24767|31.65|6.33|4.30|

Windows process peak working sets were read before process exit. The final run's separate peaks sum to 42.29 MiB before rounding. This is a conservative indicator, not a synchronized total or OS file-cache measurement. The 512 MiB target held on these synthetic runs. No full Wikipedia or CUDA benchmark was run. Leave disk space for input, the SQLite copy and hash index, split JSONL, temporary output and optional token binaries. See [reproduction commands](DATASET_PIPELINE.md).

## CUDA Training & Inference Memory Summary (16 December 2026)

- **Sustained GPU Training (RTX 3050 6 GiB, `VEDH-7.5M`, 30 steps, `ctx=512`):**
  - Recommended default (`fp16`, `micro_batch=8`, `accum=2`): `31,640.56 tok/s`, `1,580.25 MiB` allocated, `1,606.0 MiB` reserved, `2,621.5 MiB` total GPU used, `1,568.18 MiB` process peak RAM, `58.03°C` peak GPU temperature.
  - Fastest peak (`fp16`, `micro_batch=16`, `accum=1`): `32,201.35 tok/s`, `3,068.0 MiB` reserved, `4,083.5 MiB` total GPU used (under `4.5 GiB` limit).
  - With gradient checkpointing (`fp16`, `micro_batch=4`, `accum=2`): `22,191.47 tok/s`, `289.45 MiB` allocated, `342.0 MiB` reserved.
- **Offline CPU Inference (Rust `vedh-cli`, `INT8` `.vedhq` default):** `23.35 MB` peak RSS, `8.07 MB` disk file, `164.80 tok/s` (`24.8x` less RAM than PyTorch CPU weight-only `578.09 MB`).
- **Disk Storage Recommendation:** Allocate at least `387 MiB` for checkpoints/logs of Experiments A/B/C beyond the prepared binary/JSONL corpus storage.
