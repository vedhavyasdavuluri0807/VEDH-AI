"""Extended lightweight terminal training dashboard reading real measured metrics."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class DashboardSnapshot:
    """Real-time or persisted snapshot of language training progress."""

    model_name: str
    parameter_count: int
    device: str
    current_step: int
    max_steps: int
    progress_pct: float
    tokens_processed: int
    max_tokens: Optional[int]
    train_loss: float
    val_loss: Optional[float]
    perplexity: Optional[float]
    learning_rate: float
    tokens_per_sec: float
    gpu_memory_mb: float
    gpu_peak_memory_mb: float
    elapsed_seconds: float
    eta_seconds: Optional[float]
    status: str = "running"
    model_version: str = "0.3.0"
    dataset_name: str = "local"
    unique_dataset_tokens: int = 0
    epoch: int = 1
    latest_checkpoint: str = ""
    sample_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _format_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "n/a"
    total = int(round(seconds))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def format_dashboard(snap: DashboardSnapshot) -> str:
    """Format a compact ASCII progress table from real training metrics."""
    bar_width = 22
    filled = int(round((max(0.0, min(100.0, snap.progress_pct)) / 100.0) * bar_width))
    bar = "#" * filled + "-" * (bar_width - filled)
    val_str = f"{snap.val_loss:.4f}" if snap.val_loss is not None else "pending"
    ppl_str = f"{snap.perplexity:.2f}" if snap.perplexity is not None else "pending"
    tok_budget = (
        f"{snap.tokens_processed:,}/{snap.max_tokens:,}"
        if snap.max_tokens
        else f"{snap.tokens_processed:,}"
    )
    sample_preview = (snap.sample_text.replace("\n", " ")[:48] + "...") if len(snap.sample_text) > 48 else snap.sample_text.replace("\n", " ")
    ckpt_name = Path(snap.latest_checkpoint).name if snap.latest_checkpoint else "none"

    width = 72
    lines = [
        "+" + "-" * width + "+",
        f"| VEDH-AI Training Dashboard [{snap.status.upper():^18}]".ljust(width + 1) + "|",
        "+" + "-" * width + "+",
        f"| Model          : {snap.model_name} v{snap.model_version} ({snap.parameter_count:,} params)".ljust(width + 1) + "|",
        f"| Dataset        : {snap.dataset_name} ({snap.unique_dataset_tokens:,} unique tok)".ljust(width + 1) + "|",
        f"| Device / Ep    : {snap.device} | epoch {snap.epoch} | step {snap.current_step}/{snap.max_steps}".ljust(width + 1) + "|",
        f"| Progress       : [{bar}] {snap.progress_pct:5.1f}%".ljust(width + 1) + "|",
        f"| Processed Tok  : {tok_budget} ({snap.tokens_per_sec:,.1f} tok/s sustained)".ljust(width + 1) + "|",
        f"| Loss / PPL     : train={snap.train_loss:.4f} | val={val_str} | ppl={ppl_str}".ljust(width + 1) + "|",
        f"| Learning Rate  : {snap.learning_rate:.6g}".ljust(width + 1) + "|",
        f"| GPU Memory     : {snap.gpu_memory_mb:.1f} MB (peak {snap.gpu_peak_memory_mb:.1f} MB)".ljust(width + 1) + "|",
        f"| Elapsed / ETA  : {_format_duration(snap.elapsed_seconds)} / {_format_duration(snap.eta_seconds)}".ljust(width + 1) + "|",
        f"| Checkpoint     : {ckpt_name}".ljust(width + 1) + "|",
    ]
    if sample_preview:
        lines.append(f"| Sample         : {sample_preview}".ljust(width + 1) + "|")
    lines.append("+" + "-" * width + "+")
    return "\n".join(lines)


class TerminalTrainingDashboard:
    """Prints real measured training snapshots to the terminal."""

    def __init__(self, stream: Any = None) -> None:
        self.stream = stream or sys.stdout

    def update(self, snapshot: DashboardSnapshot) -> str:
        rendered = format_dashboard(snapshot)
        print(rendered, file=self.stream, flush=True)
        return rendered


def load_and_render_dashboard(metrics_json_path: str | Path) -> str:
    """Load real exported training metrics from JSON and render the dashboard."""
    path = Path(metrics_json_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Training metrics file not found at '{path}'. Run `train-language` first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    latest = payload.get("latest_snapshot")
    if not latest:
        raise ValueError(f"No 'latest_snapshot' found in {path}.")
    snap = DashboardSnapshot(**latest)
    return format_dashboard(snap)
