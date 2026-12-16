# Milestone 3 Measured Benchmarks (16 December 2026)

## 1. Sustained CUDA Training Benchmarks (`VEDH-7.5M`, RTX 3050 6 GB, PyTorch `2.14.1+cu126`)

Each configuration ran **30 timed optimizer steps** after 4 warmup steps on synthetic batches (`docs/gpu_benchmarks.json`), measuring forward/backward/optimizer wall time (`torch.cuda.synchronize()`), PyTorch allocated & reserved VRAM, total GPU memory used (`cuda.mem_get_info()`), Win32 peak system RAM (`PeakWorkingSetSize`), GPU temperature (`nvidia-smi`), and gradient finite health (`non_finite_steps = 0` across all 13 cases).

| Context | Micro-Batch | Precision | Accum | Eff. Batch | Ckpt | Tok/s | Opt Steps/s | Alloc MiB | Reserved MiB | Total GPU Used MiB | Process Peak RAM MiB | Max Temp °C | Loss | Grad Norm |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | `fp32` | 1 | 1 | `False` | `6,125.50` | `47.86` | `163.18` | `188.0` | `1,195.5` | `1,234.55` | `43.75` | `2.215724` | `2.3376` |
| 512 | 4 | `fp32` | 1 | 4 | `False` | `18,765.99` | `9.16` | `1,094.91` | `1,166.0` | `2,173.5` | `1,283.28` | `51.75` | `4.930673` | `1.3170` |
| 512 | 4 | `fp32` | 1 | 4 | `True` | `13,529.10` | `6.61` | `304.19` | `378.0` | `1,385.5` | `1,287.79` | `54.06` | `4.930673` | `1.3170` |
| 128 | 1 | `fp16` | 1 | 1 | `False` | `4,384.19` | `34.25` | `162.18` | `192.0` | `1,205.5` | `1,537.40` | `50.91` | `2.236237` | `2.4314` |
| 256 | 4 | `fp16` | 1 | 4 | `False` | `33,056.79` | `32.28` | `364.51` | `392.0` | `1,407.5` | `1,545.88` | `53.78` | `4.272165` | `1.6078` |
| 512 | 4 | `fp16` | 2 | 8 | `False` | `29,594.03` | `7.23` | `868.45` | `878.0` | `1,893.5` | `1,546.87` | `56.03` | `4.741951` | `1.0831` |
| **512** | **8** | **`fp16`** | **2** | **16** | **`False`** | **`31,640.56`** | **`3.86`** | **`1,580.25`** | **`1,606.0`** | **`2,621.5`** | **`1,568.18`** | **`58.03`** | **`5.520825`** | **`0.9995`** |
| 512 | 16 | `fp16` | 1 | 16 | `False` | `32,201.35` | `3.93` | `2,983.31` | `3,068.0` | `4,083.5` | `1,576.67` | `59.41` | `6.344696` | `0.7460` |
| 512 | 4 | `fp16` | 2 | 8 | `True` | `22,191.47` | `5.42` | `289.45` | `342.0` | `1,357.5` | `1,576.67` | `60.31` | `4.741951` | `1.0831` |
| 128 | 1 | `bf16` | 1 | 1 | `False` | `5,137.71` | `40.14` | `162.18` | `192.0` | `1,213.5` | `1,797.77` | `58.28` | `2.234497` | `2.4300` |
| 512 | 4 | `bf16` | 2 | 8 | `False` | `27,065.26` | `6.61` | `870.45` | `902.0` | `1,923.5` | `1,806.25` | `60.75` | `4.741779` | `1.0825` |
| 512 | 8 | `bf16` | 2 | 16 | `False` | `27,972.75` | `3.41` | `1,580.24` | `1,670.0` | `2,691.5` | `1,807.19` | `61.78` | `5.519821` | `0.9968` |
| 512 | 16 | `bf16` | 1 | 16 | `False` | `29,495.35` | `3.60` | `2,983.30` | `3,196.0` | `4,217.5` | `1,807.42` | `62.47` | `6.344154` | `0.7445` |

All rows remained comfortably under the `4.5 GiB` (`4,608 MiB`) GPU target with zero OOMs and `non_finite_steps = 0`.
- **Fastest peak throughput at `ctx=512`:** `fp16, micro_batch=16, accum=1` (`32,201.35 tok/s`, `4,083.5 MiB` total GPU used).
- **Recommended default for Windows stability:** `fp16, micro_batch=8, accum=2` (`31,640.56 tok/s` — 98.3% of peak speed while saving `1,462 MiB` VRAM).

## 2. Rust Inference Runtime (`candle-core 0.11.1`, `safetensors 0.8.0`) vs Python (`10,240` Tokens)

| Runtime & Precision | Artifact Size | Load Time (ms) | Peak RSS (MB) | Mean TTFT (ms) | Decode (tok/s) | 10,240-tok Val Loss / PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python F32 (`pilot_final.pt`, full ckpt, CPU) | `92,235,017 B` | `123.40` | `630.67` | `3.53` | `227.96` | `6.763844` / `865.96` |
| Python F32 (`pilot_weights_only.pt`, CPU) | `32,321,781 B` | `127.06` | `578.09` | `4.19` | `202.99` | `6.763844` / `865.96` |
| Python F32 (`pilot_weights_only.pt`, CUDA) | `32,321,781 B` | `256.49` | `982.28` (+`70.86 MB` VRAM) | `4.12` | `251.90` | `6.763844` / `865.96` |
| Rust F32 (`model.safetensors`, KV CPU) | `30,198,668 B` | `28.05` | `65.79` | `31.14` | `159.18` | `6.763844` / `865.96` |
| **Rust INT8 (`.vedhq`, KV CPU — default)** | **`8,070,872 B`** | **`7.26`** | **`23.35`** | **`29.84`** | **`164.80`** | **`6.763767` / `865.90`** |
| Rust INT4 (`.vedhq4`, KV CPU) | `5,201,952 B` | `3.79` | `20.63` | `34.90` | `140.92` | `6.763395` / `865.58` |

## 3. Dataset Engine (`vedh-data` Release, 100k Synthetic JSONL)

Measured via `.\.venv\Scripts\python.exe scripts/benchmark_data.py 100000`:
- Wall time: `4.96 s` (`20,174.8 docs/s`, `32,588,890 B` source -> `90,074` train / `4,953` val / `4,973` test)
- Memory peaks: `worker_peak_mib = 6.09`, `adapter_peak_mib = 31.51`, `launcher_peak_mib = 4.29`
