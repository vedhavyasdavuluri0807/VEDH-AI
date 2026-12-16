# Training readiness, 16 December 2026

The existing 7,547,911 parameter architecture and 4096 vocabulary remain the baseline. Synthetic CUDA execution succeeded with driver 621.47 and torch 2.14.1+cu126, compute capability 8.6. FP16 and BF16 tensor operations and model gradients were finite.

Run from the repository root in PowerShell

```powershell
.venv\Scripts\python scripts/verify_cuda.py --out C:\workspace\vedh-cuda.json
.venv\Scripts\python scripts/benchmark_training.py --out C:\workspace\vedh-gpu-benchmarks.json
.venv\Scripts\python scripts/estimate_training.py --benchmark C:\workspace\vedh-gpu-benchmarks.json --out C:\workspace\vedh-experiments.json
.venv\Scripts\python scripts/verify_runtime.py
```

Benchmark cases run four measured updates after one warmup, on repeated synthetic tokens. Timings synchronize CUDA and measure forward, backward and optimizer work. They exclude data loading and evaluation. Process RAM peaks are cumulative within the benchmark process. Allocation and reservation are PyTorch counters, not total VRAM used by Windows. The 30-second check occurs between updates and cannot cancel a stuck kernel.

Use the best stable under-budget row as a provisional configuration. FP16, context 512 and micro-batch 16 reserved 3068 MiB in preliminary runs. Start real-data validation at batch 8, accumulation 2 to retain effective batch 16 while leaving memory headroom. Gradient checkpointing is evaluated only by the benchmark wrapper and is not enabled in production training.

Experiment JSON separates measured throughput from estimated compute time. A, B and C consume 1M, 10M and 50M tokens respectively. Unique corpus size must be measured after deduplication and training split tokenization. A smaller unique corpus will be repeated. Current token budgets stop at update boundaries, so a final partial update needs explicit enforcement before claiming exact token consumption.

The existing trainer saves optimizer, scheduler, scaler, RNG and dataset cursor. Existing recovery tests pass. OOM now clears incomplete gradients and raises. Automatic micro-batch reduction and exact replay after OOM are still unimplemented. Resume from a valid saved checkpoint. Never save partially updated optimizer state after an OOM during optimizer.step.

No real experiment has started. Recommend A only after dependency review, approved licensed corpus, exact budget handling and checkpoint replay validation on CUDA. Neither dataset size nor elapsed experiment time has been measured on real text.
