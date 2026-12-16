# Hardware and measurements

Windows 11 target with 16 GB RAM and an RTX 3050 6 GB. Dataset preparation uses CPU and disk. No VRAM is required. The CUDA training budget has not been validated. Start with two workers and a 128 MiB processing budget. The budget sets batch and SQLite cache sizes, not a hard OS ceiling. Individual record sizes, XML parser buffers, SQLite and interpreter overhead affect actual memory. Use trusted bounded inputs.

Synthetic JSONL release runs on this Windows host, two workers and 128 MiB budget. Wall time includes process startup, input hashing, staging and final split export. Fixture generation is excluded.

| Rows | Input bytes | Seconds | Rows/s | Train | Val | Test | Adapter peak MiB | Worker peak MiB | Launcher peak MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|100000|32588890|4.81|20771|90074|4953|4973|30.91|6.11|4.63|
|500000|163388890|35.66|14023|450056|25177|24767|31.41|6.29|4.24|
|500000 final build|163388890|36.05|13871|450056|25177|24767|31.65|6.33|4.30|

Windows process peak working sets were read before process exit. The final run's separate peaks sum to 42.29 MiB before rounding. This is a conservative indicator, not a synchronized total or OS file-cache measurement. The 512 MiB target held on these synthetic runs. No full Wikipedia or CUDA benchmark was run. Leave disk space for input, the SQLite copy and hash index, split JSONL, temporary output and optional token binaries. See [reproduction commands](DATASET_PIPELINE.md).

CUDA training measurements are now available in BENCHMARKS.md. Short model benchmarks passed on the RTX 3050. The reported memory target held for tested configurations only.
