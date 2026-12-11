"""Dataset loading, validation, leak-free splitting, and batching for VEDH-AI."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from training.binary_dataset import MemoryMappedTokenDataset
from training.prepare_dataset import load_raw_documents, normalize_text
from vedh.tokenizer import ByteLevelBPETokenizer


def load_documents_from_path(path: str | Path) -> List[str]:
    """Load and validate text documents from local .txt, .jsonl, .csv, .md, or .bz2 inputs."""
    raw_docs, _ = load_raw_documents(path)
    documents = [normalize_text(doc.text) for doc in raw_docs]
    documents = [doc for doc in documents if doc]
    validate_documents(documents)
    return documents


def validate_documents(documents: Sequence[str], min_docs: int = 2) -> None:
    """Ensure dataset is non-empty and contains enough documents for split."""
    if not documents:
        raise ValueError("Dataset contains no non-empty documents.")
    if len(documents) < min_docs:
        raise ValueError(
            f"Dataset contains only {len(documents)} document(s); need at least {min_docs} for train/val split."
        )


def split_documents(
    documents: Sequence[str],
    val_split: float = 0.1,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Split documents into train and validation sets with zero document leakage."""
    validate_documents(documents, min_docs=2)
    if not 0.0 < val_split < 1.0:
        raise ValueError(f"val_split must be between 0 and 1, got {val_split}")

    indices = list(range(len(documents)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = max(1, int(round(len(documents) * val_split)))
    if val_count >= len(documents):
        val_count = len(documents) - 1

    val_indices = set(indices[:val_count])
    train_docs = [documents[i] for i in range(len(documents)) if i not in val_indices]
    val_docs = [documents[i] for i in range(len(documents)) if i in val_indices]
    return train_docs, val_docs


class LanguageModelingDataset(Dataset[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Tokenized next-token prediction dataset constructed from isolated document splits."""

    def __init__(
        self,
        documents: Sequence[str],
        tokenizer: ByteLevelBPETokenizer,
        context_length: int,
    ) -> None:
        if context_length < 2:
            raise ValueError(f"context_length must be >= 2, got {context_length}")
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.pad_id = tokenizer.pad_id
        self.samples: List[Tuple[List[int], List[int], List[int]]] = []

        stream: List[int] = []
        for doc in documents:
            doc_ids = tokenizer.encode(doc, add_bos=True, add_eos=True)
            if len(doc_ids) >= 2:
                stream.extend(doc_ids)

        if len(stream) < 2:
            raise ValueError("Tokenized document stream is too short to form training pairs.")

        self.unique_tokens = len(stream)
        seq_len = context_length
        stride = max(1, seq_len // 2)
        if len(stream) <= seq_len + 1:
            chunk = stream
            inp = chunk[:-1]
            tgt = chunk[1:]
            mask = [1] * len(inp)
            if len(inp) < seq_len:
                pad_needed = seq_len - len(inp)
                inp = inp + [self.pad_id] * pad_needed
                tgt = tgt + [self.pad_id] * pad_needed
                mask = mask + [0] * pad_needed
            self.samples.append((inp, tgt, mask))
        else:
            for start in range(0, len(stream) - 1, stride):
                chunk = stream[start : start + seq_len + 1]
                if len(chunk) < 2:
                    break
                inp = chunk[:-1]
                tgt = chunk[1:]
                mask = [1] * len(inp)
                if len(inp) < seq_len:
                    pad_needed = seq_len - len(inp)
                    inp = inp + [self.pad_id] * pad_needed
                    tgt = tgt + [self.pad_id] * pad_needed
                    mask = mask + [0] * pad_needed
                self.samples.append((inp, tgt, mask))
                if start + seq_len + 1 >= len(stream):
                    break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inp, tgt, mask = self.samples[idx]
        return (
            torch.tensor(inp, dtype=torch.long),
            torch.tensor(tgt, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
        )


def build_language_datasets(
    dataset_path: str | Path,
    tokenizer: ByteLevelBPETokenizer,
    context_length: int,
    val_split: float = 0.1,
    seed: int = 42,
    prefer_binary: bool = True,
) -> Tuple[Dataset, Dataset, Dict[str, int]]:
    """Load documents, manifest.json, or memory-mapped binary splits with zero leakage."""
    target = Path(dataset_path)
    if target.is_file() and target.name == "manifest.json":
        manifest = json.loads(target.read_text(encoding="utf-8"))
        bin_splits = manifest.get("binary_splits", {})
        if (
            prefer_binary
            and "train" in bin_splits
            and "val" in bin_splits
            and Path(bin_splits["train"]["bin_path"]).exists()
            and Path(bin_splits["val"]["bin_path"]).exists()
        ):
            train_ds = MemoryMappedTokenDataset(
                bin_splits["train"]["bin_path"],
                context_length=context_length,
                pad_id=tokenizer.pad_id,
            )
            val_ds = MemoryMappedTokenDataset(
                bin_splits["val"]["bin_path"],
                context_length=context_length,
                pad_id=tokenizer.pad_id,
            )
            stats = {
                "total_documents": int(manifest["statistics"]["retained_documents"]),
                "train_documents": int(manifest["splits"]["train"]["documents"]),
                "val_documents": int(manifest["splits"]["val"]["documents"]),
                "train_sequences": len(train_ds),
                "val_sequences": len(val_ds),
                "unique_train_tokens": train_ds.unique_tokens,
                "unique_val_tokens": val_ds.unique_tokens,
            }
            return train_ds, val_ds, stats

        train_docs = load_documents_from_path(manifest["splits"]["train"]["path"])
        val_docs = load_documents_from_path(manifest["splits"]["val"]["path"])
        total_docs = len(train_docs) + len(val_docs)
    else:
        docs = load_documents_from_path(target)
        train_docs, val_docs = split_documents(docs, val_split=val_split, seed=seed)
        total_docs = len(docs)

    train_ds = LanguageModelingDataset(train_docs, tokenizer, context_length=context_length)
    val_ds = LanguageModelingDataset(val_docs, tokenizer, context_length=context_length)
    stats = {
        "total_documents": total_docs,
        "train_documents": len(train_docs),
        "val_documents": len(val_docs),
        "train_sequences": len(train_ds),
        "val_sequences": len(val_ds),
        "unique_train_tokens": train_ds.unique_tokens,
        "unique_val_tokens": val_ds.unique_tokens,
    }
    return train_ds, val_ds, stats
