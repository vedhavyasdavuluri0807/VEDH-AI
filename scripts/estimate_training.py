"""Estimate token-budget experiments from measured benchmark results."""
import argparse
import json
import math
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--benchmark",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
a=p.parse_args()
rows=json.loads(a.benchmark.read_text())
best=max((r for r in rows if r.get("stable") and r.get("peak_reserved_mib",1e9)<4608),
         key=lambda r:r["tokens_per_second"])
experiments=[]
for label,budget in zip("ABC",[1000000,10000000,50000000]):
    tokens_step=best["context"]*best["effective_batch"]
    steps=math.ceil(budget/tokens_step)
    experiments.append(dict(name=label,approval_required=True,total_training_tokens=budget,
        unique_corpus_tokens="Must be measured after preparing the approved training split",
        repetitions="total_training_tokens / measured_unique_corpus_tokens",
        steps=steps,last_step_requires_token_cap=True,context=best["context"],
        micro_batch=best["micro_batch"],gradient_accumulation=best["accumulation"],
        precision=best["precision"],estimated_compute_seconds=budget/best["tokens_per_second"],
        measured_peak_reserved_mib=best["peak_reserved_mib"],
        estimated_checkpoint_mib=best["parameters"]*12/2**20,
        learning_rate=0.0003,warmup_steps=min(100,max(1,steps//20)),
        validation_interval=max(1,min(100,steps//10)),
        duration_excludes="data loading, validation, checkpoint IO, thermal variation",
        evaluation="Held-out loss and perplexity, repetition and fixed prompt review"))
a.out.write_text(json.dumps(experiments,indent=2))
print(json.dumps(experiments,indent=2))
