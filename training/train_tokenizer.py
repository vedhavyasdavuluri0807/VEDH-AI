"""Local BPE tokenizer training entrypoint with train-only split isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from training.dataset import load_documents_from_path, split_documents
from training.evaluate_tokenizer import evaluate_tokenizer
from vedh.config import VEDHConfig
from vedh.tokenizer import ByteLevelBPETokenizer


def train_tokenizer_from_config(
    config: VEDHConfig,
    dataset_path: str | Path,
    output_path: Optional[str | Path] = None,
    train_only: bool = True,
) -> Dict[str, Any]:
    """Train a ByteLevelBPETokenizer deterministically using only the training partition."""
    target = Path(dataset_path)
    eval_docs = []

    if target.is_file() and target.name == "manifest.json":
        manifest = json.loads(target.read_text(encoding="utf-8"))
        train_docs = load_documents_from_path(manifest["splits"]["train"]["path"])
        if "val" in manifest.get("splits", {}):
            eval_docs = load_documents_from_path(manifest["splits"]["val"]["path"])
    else:
        all_docs = load_documents_from_path(target)
        if train_only and len(all_docs) >= 2:
            train_docs, eval_docs = split_documents(
                all_docs, val_split=config.training.val_split, seed=config.seed
            )
        else:
            train_docs = all_docs

    tokenizer = ByteLevelBPETokenizer(config.tokenizer)
    stats = tokenizer.train(
        texts=train_docs,
        vocab_size=config.tokenizer.vocab_size,
        min_frequency=config.tokenizer.min_frequency,
    )

    save_path = (
        Path(output_path)
        if output_path
        else Path(config.training.checkpoint_dir) / "tokenizer.json"
    )
    tokenizer.save(save_path)

    eval_metrics = (
        evaluate_tokenizer(tokenizer, eval_docs).to_dict() if eval_docs else None
    )

    log_dir = Path(config.training.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "dataset_path": str(dataset_path),
        "tokenizer_path": str(save_path),
        "train_only_isolated": train_only,
        "train_documents": len(train_docs),
        "held_out_eval_documents": len(eval_docs),
        **stats,
        "eval_metrics": eval_metrics,
    }
    with (log_dir / "tokenizer_train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
