"""Estimate token-budget experiments from sustained measured GPU benchmark results."""
import argparse
import json
import math
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--benchmark", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()

rows = json.loads(a.benchmark.read_text(encoding="utf-8"))
# Choose fastest stable row comfortably below 4.5 GiB (4608 MiB) VRAM target; prefer gradient accum >= 2 or highest tok/s
candidates = [
    r
    for r in rows
    if r.get("stable") and r.get("peak_reserved_mib", 1e9) < 4608 and r.get("context", 0) >= 512
]
if not candidates:
    candidates = [r for r in rows if r.get("stable") and r.get("peak_reserved_mib", 1e9) < 4608]
best = max(candidates, key=lambda r: r["tokens_per_second"])

experiments = []
for label, budget in zip(("A", "B", "C"), (1_000_000, 10_000_000, 50_000_000)):
    tokens_per_step = best["context"] * best["effective_batch"]
    steps = math.ceil(budget / tokens_per_step)
    est_compute_s = round(budget / best["tokens_per_second"], 2)
    est_ckpt_mib = round(best["parameters"] * 12 / (2**20), 2)
    # 3 checkpoints (init, best, latest) + quantized exports + logs + safety margin
    req_storage_mib = round(est_ckpt_mib * 3 + 128.0, 2)
    experiments.append(
        {
            "name": label,
            "approval_required": True,
            "total_training_tokens": budget,
            "unique_corpus_tokens": "Must be measured after preparing the approved training split (e.g. >= 50M unique tokens for 1-epoch coverage in Experiment C)",
            "repetitions": "total_training_tokens / measured_unique_corpus_tokens",
            "steps": steps,
            "last_step_token_cap_enforced": True,
            "context": best["context"],
            "micro_batch": best["micro_batch"],
            "gradient_accumulation": best["accumulation"],
            "effective_batch_size": best["effective_batch"],
            "precision": best["precision"],
            "amp_dtype": best["precision"],
            "gradient_checkpointing": bool(best.get("checkpointing", False)),
            "measured_tokens_per_second": best["tokens_per_second"],
            "measured_optimizer_steps_per_second": best.get("optimizer_steps_per_second"),
            "estimated_compute_seconds": est_compute_s,
            "estimated_compute_minutes": round(est_compute_s / 60.0, 2),
            "estimated_peak_vram_allocated_mib": best["peak_allocated_mib"],
            "estimated_peak_vram_reserved_mib": best["peak_reserved_mib"],
            "estimated_total_gpu_used_mib": best.get("total_gpu_used_mib"),
            "estimated_peak_ram_mib": best["process_peak_ram_mib"],
            "estimated_checkpoint_mib": est_ckpt_mib,
            "required_storage_mib": req_storage_mib,
            "learning_rate": 0.0003,
            "min_learning_rate": 0.00003,
            "warmup_steps": min(100, max(1, steps // 20)),
            "validation_interval": max(1, min(100, steps // 10)),
            "checkpoint_interval": max(1, min(250, steps // 4)),
            "duration_excludes": "data loading, validation evaluations, checkpoint disk IO, thermal throttling",
            "evaluation": "Held-out validation perplexity, repetition metrics, fixed diagnostic prompts, and decision-head suite",
        }
    )

a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(experiments, indent=2) + "\n", encoding="utf-8")
print(json.dumps(experiments, indent=2))
