"""Local BPE tokenizer training entrypoint and helper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from training.dataset import load_documents_from_path
from vedh.config import VEDHConfig
from vedh.tokenizer import ByteLevelBPETokenizer


def train_tokenizer_from_config(
    config: VEDHConfig,
    dataset_path: str | Path,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Train a ByteLevelBPETokenizer deterministically on local dataset files."""
    documents = load_documents_from_path(dataset_path)
    tokenizer = ByteLevelBPETokenizer(config.tokenizer)
    stats = tokenizer.train(
        texts=documents,
        vocab_size=config.tokenizer.vocab_size,
        min_frequency=config.tokenizer.min_frequency,
    )

    save_path = Path(output_path) if output_path else Path(config.training.checkpoint_dir) / "tokenizer.json"
    tokenizer.save(save_path)

    log_dir = Path(config.training.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset_path": str(dataset_path),
        "tokenizer_path": str(save_path),
        **stats,
    }
    with (log_dir / "tokenizer_train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary

