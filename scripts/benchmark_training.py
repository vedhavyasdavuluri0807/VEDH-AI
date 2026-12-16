"""Bounded synthetic CUDA benchmark, never a production training entry point."""
import argparse
import json
import sys
import time
import runpy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from vedh.config import VEDHConfig
from vedh.model import VEDHModel


def measure(context, batch, precision, accumulation=1, steps=4, checkpointing=False):
    torch.manual_seed(42)
    torch.cuda.empty_cache()
    cfg = VEDHConfig.from_json("configs/default.json")
    model = VEDHModel(cfg.model, cfg.decision).cuda().train()
    if checkpointing:
        from torch.utils.checkpoint import checkpoint
        for block in model.blocks:
            original = block.forward
            def wrapped(x, attention_mask=None, original=original):
                return checkpoint(original, x, attention_mask, use_reentrant=False)
            block.forward = wrapped
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    x = torch.randint(4, cfg.model.vocab_size, (batch, context), device="cuda")
    y = torch.roll(x, -1, 1)
    torch.cuda.reset_peak_memory_stats()
    times = dict(forward=0., backward=0., optimizer=0.)
    start = time.perf_counter()
    stable = True
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(accumulation):
            torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.autocast("cuda", dtype=dtype, enabled=precision != "fp32"):
                _, loss = model(x, targets=y)
                loss = loss / accumulation
            torch.cuda.synchronize()
            if step:
                times["forward"] += time.perf_counter() - t
            t = time.perf_counter()
            scaler.scale(loss).backward()
            torch.cuda.synchronize()
            if step:
                times["backward"] += time.perf_counter() - t
        t = time.perf_counter()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        stable &= bool(torch.isfinite(loss) and torch.isfinite(norm))
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        if step:
            times["optimizer"] += time.perf_counter() - t
        if time.perf_counter() - start > 30:
            raise TimeoutError("case exceeded 30 seconds")
    return dict(context=context, micro_batch=batch, precision=precision,
        accumulation=accumulation, effective_batch=batch*accumulation,
        parameters=model.count_parameters(), stable=stable, loss=loss.item()*accumulation,
        gradient_norm=norm.item(), tokens_per_second=batch*context*accumulation*steps/sum(times.values()),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        checkpointing=checkpointing,
        process_peak_ram_mib=runpy.run_path(str(Path(__file__).resolve().parents[1] /
            "rust/vedh-data/adapter.py"))["peak_mib"](),
        timings_seconds=times, status="measured")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = []
    cases = [(128,1,"fp32",1),(128,1,"fp16",1),(128,1,"bf16",1),
             (256,2,"fp16",1),(512,4,"fp16",1),(512,8,"fp16",1),
             (512,16,"fp16",1),(512,4,"fp16",2)]
    for c,b,d,a in cases:
        if d == "bf16" and not torch.cuda.is_bf16_supported():
            continue
        try:
            result = measure(c,b,d,a)
        except (torch.cuda.OutOfMemoryError, TimeoutError) as e:
            result = dict(context=c,micro_batch=b,precision=d,status=type(e).__name__)
        rows.append(result)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2))
        print(json.dumps(result), flush=True)
        if result.get("peak_reserved_mib",0)>4608 or result["status"] != "measured":
            break
    result = measure(512, 4, "fp16", checkpointing=True)
    rows.append(result)
    args.out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
