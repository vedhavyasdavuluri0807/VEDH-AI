"""Sustained synthetic CUDA training benchmark (never a production training entry point)."""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from vedh.config import VEDHConfig
from vedh.model import VEDHModel


def _peak_ram_mib() -> float:
    import ctypes as c
    import ctypes.wintypes as wt

    if sys.platform != "win32":
        import resource

        div = 1048576 if sys.platform == "darwin" else 1024
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / div, 2)

    class Counters(c.Structure):
        _fields_ = [("cb", wt.DWORD), ("faults", wt.DWORD), ("values", c.c_size_t * 8)]

    k32 = c.windll.kernel32
    psapi = c.windll.psapi
    k32.GetCurrentProcess.restype = wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, c.POINTER(Counters), wt.DWORD]
    psapi.GetProcessMemoryInfo.restype = wt.BOOL
    info = Counters()
    info.cb = c.sizeof(info)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), c.byref(info), info.cb):
        raise c.WinError()
    return round(info.values[0] / 2**20, 2)


def _gpu_temp_and_used_mib() -> tuple[float | None, float]:
    free_b, total_b = torch.cuda.mem_get_info()
    total_used_mib = (total_b - free_b) / (2**20)
    temp_c = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        temp_c = float(out.splitlines()[0].strip())
    except Exception:
        temp_c = None
    return temp_c, round(total_used_mib, 2)


def measure(
    context: int,
    batch: int,
    precision: str,
    accumulation: int = 1,
    steps: int = 30,
    warmup: int = 4,
    checkpointing: bool = False,
) -> dict:
    torch.manual_seed(42)
    torch.cuda.empty_cache()
    cfg = VEDHConfig.from_json("configs/default.json")
    model = VEDHModel(cfg.model, cfg.decision).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    x = torch.randint(4, cfg.model.vocab_size, (batch, context), device="cuda")
    y = torch.roll(x, -1, 1)
    torch.cuda.reset_peak_memory_stats()

    temp_start, _ = _gpu_temp_and_used_mib()
    temp_max = temp_start
    times = dict(forward=0.0, backward=0.0, optimizer=0.0)
    stable = True
    non_finite_grads = 0
    loss_val = float("nan")
    grad_norm_val = float("nan")
    total_used_peak_mib = 0.0

    for step in range(warmup + steps):
        is_timed = step >= warmup
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(accumulation):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=dtype, enabled=(precision != "fp32")):
                _, loss = model(x, targets=y, gradient_checkpointing=checkpointing)
                assert loss is not None
                scaled_loss = loss / accumulation
            torch.cuda.synchronize()
            if is_timed:
                times["forward"] += time.perf_counter() - t0
            t1 = time.perf_counter()
            scaler.scale(scaled_loss).backward()
            torch.cuda.synchronize()
            if is_timed:
                times["backward"] += time.perf_counter() - t1
            accum_loss += float(loss.item()) / accumulation

        t2 = time.perf_counter()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step_finite = math.isfinite(accum_loss) and bool(torch.isfinite(norm))
        stable &= step_finite
        if not step_finite:
            non_finite_grads += 1
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        if is_timed:
            times["optimizer"] += time.perf_counter() - t2
        loss_val = accum_loss
        grad_norm_val = float(norm.item()) if torch.isfinite(norm) else float("nan")
        if step % 10 == 0 or step == warmup + steps - 1:
            t_cur, used_mib = _gpu_temp_and_used_mib()
            total_used_peak_mib = max(total_used_peak_mib, used_mib)
            if t_cur is not None:
                temp_max = t_cur if temp_max is None else max(temp_max, t_cur)

    total_time = max(1e-9, sum(times.values()))
    total_tokens = batch * context * accumulation * steps
    return {
        "context": context,
        "micro_batch": batch,
        "precision": precision,
        "accumulation": accumulation,
        "effective_batch": batch * accumulation,
        "checkpointing": checkpointing,
        "measured_steps": steps,
        "parameters": model.count_parameters(),
        "stable": stable,
        "grad_healthy": stable and math.isfinite(grad_norm_val),
        "non_finite_steps": non_finite_grads,
        "loss": round(loss_val, 6),
        "gradient_norm": round(grad_norm_val, 4) if math.isfinite(grad_norm_val) else None,
        "tokens_per_second": round(total_tokens / total_time, 2),
        "optimizer_steps_per_second": round(steps / total_time, 2),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 2),
        "total_gpu_used_mib": round(total_used_peak_mib, 2),
        "process_peak_ram_mib": _peak_ram_mib(),
        "gpu_temp_start_c": temp_start,
        "gpu_temp_max_c": temp_max,
        "timings_seconds": {k: round(v, 4) for k, v in times.items()},
        "status": "measured",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=30)
    args = p.parse_args()
    rows = []
    cases = [
        (128, 1, "fp32", 1, False),
        (512, 4, "fp32", 1, False),
        (512, 4, "fp32", 1, True),
        (128, 1, "fp16", 1, False),
        (256, 4, "fp16", 1, False),
        (512, 4, "fp16", 2, False),
        (512, 8, "fp16", 2, False),
        (512, 16, "fp16", 1, False),
        (512, 4, "fp16", 2, True),
        (128, 1, "bf16", 1, False),
        (512, 4, "bf16", 2, False),
        (512, 8, "bf16", 2, False),
        (512, 16, "bf16", 1, False),
    ]
    for c, b, d, a, ckpt in cases:
        if d == "bf16" and not torch.cuda.is_bf16_supported():
            continue
        try:
            result = measure(c, b, d, a, steps=args.steps, checkpointing=ckpt)
        except (torch.cuda.OutOfMemoryError, TimeoutError) as e:
            result = {
                "context": c,
                "micro_batch": b,
                "precision": d,
                "accumulation": a,
                "checkpointing": ckpt,
                "status": type(e).__name__,
            }
        rows.append(result)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
