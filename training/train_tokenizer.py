"""Local BPE tokenizer training entrypoint with train-only isolation & compatibility checks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import torch

from training.dataset import load_documents_from_path, split_documents
from training.evaluate_tokenizer import evaluate_tokenizer
from vedh.config import VEDHConfig
from vedh.tokenizer import ByteLevelBPETokenizer


def verify_tokenizer_checkpoint_compatibility(
    tokenizer: ByteLevelBPETokenizer,
    checkpoint_path: str | Path,
) -> Dict[str, Any]:
    """Verify tokenizer vocabulary & special IDs match an existing trained model checkpoint.

    Raises ValueError rather than silently altering the vocabulary of a trained checkpoint.
    """
    ckpt = Path(checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    ckpt_cfg = VEDHConfig.from_dict(payload["config"])

    expected_vocab = ckpt_cfg.model.vocab_size
    if tokenizer.vocab_size != expected_vocab:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match trained checkpoint "
            f"vocab_size ({expected_vocab}). Refusing to mutate trained model embeddings."
        )

    expected_specials = {
        ckpt_cfg.tokenizer.pad_token: 0,
        ckpt_cfg.tokenizer.bos_token: 1,
        ckpt_cfg.tokenizer.eos_token: 2,
        ckpt_cfg.tokenizer.unk_token: 3,
    }
    for tok_str, expected_id in expected_specials.items():
        actual_id = tokenizer.token_to_id.get(tok_str)
        if actual_id != expected_id:
            raise ValueError(
                f"Special token '{tok_str}' ID mismatch: tokenizer has {actual_id}, checkpoint expects {expected_id}."
            )

    return {
        "compatible": True,
        "vocab_size": tokenizer.vocab_size,
        "checkpoint": str(ckpt),
    }


def _stream_jsonl_texts(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)["text"]


def train_tokenizer_from_config(
    config: VEDHConfig,
    dataset_path: str | Path,
    output_path: Optional[str | Path] = None,
    train_only: bool = True,
    max_documents: Optional[int] = None,
) -> Dict[str, Any]:
    """Train a ByteLevelBPETokenizer deterministically using only the training partition."""
    target = Path(dataset_path)
    eval_docs = []

    if target.is_file() and target.name == "manifest.json":
        manifest = json.loads(target.read_text(encoding="utf-8"))
        train_jsonl = Path(manifest["splits"]["train"]["path"])
        train_iter = _stream_jsonl_texts(train_jsonl)
        train_doc_count = int(manifest["splits"]["train"]["documents"])
        if "val" in manifest.get("splits", {}):
            eval_docs = list(_stream_jsonl_texts(Path(manifest["splits"]["val"]["path"])))
    else:
        all_docs = load_documents_from_path(target)
        if train_only and len(all_docs) >= 2:
            train_docs, eval_docs = split_documents(
                all_docs, val_split=config.training.val_split, seed=config.seed
            )
        else:
            train_docs = all_docs
        train_iter = iter(train_docs)
        train_doc_count = len(train_docs)

    tokenizer = ByteLevelBPETokenizer(config.tokenizer)
    t0 = time.perf_counter()
    stats = tokenizer.train(
        texts=train_iter,
        vocab_size=config.tokenizer.vocab_size,
        min_frequency=config.tokenizer.min_frequency,
        max_documents=max_documents,
    )
    train_seconds = round(time.perf_counter() - t0, 3)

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
        "train_documents": train_doc_count,
        "held_out_eval_documents": len(eval_docs),
        "train_seconds": train_seconds,
        **stats,
        "eval_metrics": eval_metrics,
    }
    with (log_dir / "tokenizer_train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
