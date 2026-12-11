"""Hardware training readiness benchmarks for VEDH-AI."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch

from vedh.config import VEDHConfig, detect_hardware
from vedh.model import VEDHModel


@dataclass
class BenchmarkEntry:
    """Measured VRAM, throughput, and stability for one (batch_size, context_length)."""

    batch_size: int
    context_length: int
    tokens_per_step: int
    device: str
    mixed_precision: bool
    status: str  # "ok", "oom", or "error"
    steps_measured: int
    mean_step_ms: Optional[float]
    tokens_per_sec: Optional[float]
    peak_gpu_memory_mb: Optional[float]
    finite_loss: bool
    estimated_minutes_1m_tokens: Optional[float]
    estimated_hours_10m_tokens: Optional[float]
    estimated_hours_50m_tokens: Optional[float]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_hardware_readiness_benchmark(
    config: VEDHConfig,
    batch_sizes: Sequence[int] = (4, 8, 16),
    context_lengths: Sequence[int] = (128, 256, 512),
    steps: int = 8,
    warmup_steps: int = 2,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Benchmark full VEDH-7.5M forward+backward+AdamW steps across batch/context pairs."""
    hw = detect_hardware()
    device = torch.device("cuda" if hw.cuda_available else "cpu")
    use_amp = bool(config.training.mixed_precision and device.type == "cuda")

    entries: List[Dict[str, Any]] = []
    param_count = 0

    for ctx_len in context_lengths:
        if ctx_len > config.model.context_length:
            continue
        for batch_size in batch_sizes:
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            cfg_copy = VEDHConfig.from_dict(config.to_dict())
            model = VEDHModel(cfg_copy.model, cfg_copy.decision).to(device)
            param_count = model.count_parameters(trainable_only=True)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=cfg_copy.training.learning_rate,
                weight_decay=cfg_copy.training.weight_decay,
            )
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            model.train()

            tokens_per_step = batch_size * ctx_len
            finite_all = True
            measured_times: List[float] = []

            try:
                input_ids = torch.randint(
                    0, cfg_copy.model.vocab_size, (batch_size, ctx_len), device=device
                )
                targets = torch.randint(
                    0, cfg_copy.model.vocab_size, (batch_size, ctx_len), device=device
                )

                for i in range(warmup_steps + steps):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                        _, loss = model(input_ids, targets=targets, pad_id=0)
                    assert loss is not None
                    if not math.isfinite(float(loss.item())):
                        finite_all = False
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg_copy.training.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()

                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    dt = time.perf_counter() - t0
                    if i >= warmup_steps:
                        measured_times.append(dt)

                avg_step_sec = sum(measured_times) / max(1, len(measured_times))
                tok_per_sec = tokens_per_step / max(1e-9, avg_step_sec)
                peak_mb = (
                    round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
                    if device.type == "cuda"
                    else 0.0
                )

                entry = BenchmarkEntry(
                    batch_size=batch_size,
                    context_length=ctx_len,
                    tokens_per_step=tokens_per_step,
                    device=str(device),
                    mixed_precision=use_amp,
                    status="ok",
                    steps_measured=steps,
                    mean_step_ms=round(avg_step_sec * 1000.0, 2),
                    tokens_per_sec=round(tok_per_sec, 1),
                    peak_gpu_memory_mb=peak_mb,
                    finite_loss=finite_all,
                    estimated_minutes_1m_tokens=round((1_000_000 / tok_per_sec) / 60.0, 2),
                    estimated_hours_10m_tokens=round((10_000_000 / tok_per_sec) / 3600.0, 3),
                    estimated_hours_50m_tokens=round((50_000_000 / tok_per_sec) / 3600.0, 3),
                )
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                is_oom = "out of memory" in str(exc).lower()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                entry = BenchmarkEntry(
                    batch_size=batch_size,
                    context_length=ctx_len,
                    tokens_per_step=tokens_per_step,
                    device=str(device),
                    mixed_precision=use_amp,
                    status="oom" if is_oom else "error",
                    steps_measured=0,
                    mean_step_ms=None,
                    tokens_per_sec=None,
                    peak_gpu_memory_mb=None,
                    finite_loss=False,
                    estimated_minutes_1m_tokens=None,
                    estimated_hours_10m_tokens=None,
                    estimated_hours_50m_tokens=None,
                    error=str(exc),
                )
            finally:
                del model, optimizer, scaler
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            entries.append(entry.to_dict())

    safe_candidates = [
        e
        for e in entries
        if e["status"] == "ok"
        and e["finite_loss"]
        and (
            hw.gpu_vram_gb is None
            or e["peak_gpu_memory_mb"] <= (hw.gpu_vram_gb * 1024.0 * 0.75)
        )
    ]
    if safe_candidates:
        # Prefer full 512 context if within safe VRAM (<75% of total VRAM), highest tok/s
        recommended = max(
            safe_candidates,
            key=lambda e: (e["context_length"], e["tokens_per_sec"] or 0.0),
        )
    else:
        ok_entries = [e for e in entries if e["status"] == "ok"]
        recommended = ok_entries[0] if ok_entries else None

    report = {
        "model_name": config.model_name,
        "parameter_count": param_count,
        "hardware": hw.to_dict(),
        "benchmarks": entries,
        "recommended_safe_config": recommended,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

