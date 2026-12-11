"""Lightweight terminal training dashboard reading real measured metrics."""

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
    bar_width = 24
    filled = int(round((max(0.0, min(100.0, snap.progress_pct)) / 100.0) * bar_width))
    bar = "#" * filled + "-" * (bar_width - filled)
    val_str = f"{snap.val_loss:.4f}" if snap.val_loss is not None else "pending"
    ppl_str = f"{snap.perplexity:.2f}" if snap.perplexity is not None else "pending"
    tok_budget = f"{snap.tokens_processed:,}/{snap.max_tokens:,}" if snap.max_tokens else f"{snap.tokens_processed:,}"

    lines = [
        "+" + "-" * 64 + "+",
        f"| VEDH-AI Training Dashboard [{snap.status.upper():^12}]".ljust(65) + "|",
        "+" + "-" * 64 + "+",
        f"| Model          : {snap.model_name} ({snap.parameter_count:,} params)".ljust(65) + "|",
        f"| Device         : {snap.device}".ljust(65) + "|",
        f"| Step           : {snap.current_step}/{snap.max_steps} [{bar}] {snap.progress_pct:5.1f}%".ljust(65) + "|",
        f"| Tokens         : {tok_budget} ({snap.tokens_per_sec:,.1f} tok/s)".ljust(65) + "|",
        f"| Train / Val    : loss={snap.train_loss:.4f} | val={val_str} | ppl={ppl_str}".ljust(65) + "|",
        f"| Learning Rate  : {snap.learning_rate:.6g}".ljust(65) + "|",
        f"| GPU Memory     : {snap.gpu_memory_mb:.1f} MB (peak {snap.gpu_peak_memory_mb:.1f} MB)".ljust(65) + "|",
        f"| Elapsed / ETA  : {_format_duration(snap.elapsed_seconds)} / {_format_duration(snap.eta_seconds)}".ljust(65) + "|",
        "+" + "-" * 64 + "+",
    ]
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

