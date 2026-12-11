"""Dataset loading, validation, leak-free splitting, and batching for VEDH-AI."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from vedh.tokenizer import ByteLevelBPETokenizer


def load_documents_from_path(path: str | Path) -> List[str]:
    """Load and validate text documents from a local .txt or .jsonl file or directory."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {target}")

    files: List[Path]
    if target.is_dir():
        files = sorted(
            [p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".jsonl"}]
        )
        if not files:
            raise ValueError(f"No .txt or .jsonl files found in directory: {target}")
    else:
        if target.suffix.lower() not in {".txt", ".jsonl"}:
            raise ValueError(f"Unsupported dataset format '{target.suffix}'. Expected .txt or .jsonl.")
        files = [target]

    documents: List[str] = []
    for file_path in files:
        if file_path.suffix.lower() == ".txt":
            with file_path.open("r", encoding="utf-8") as f:
                raw = f.read()
            # Split into non-empty paragraphs or lines if single-line corpus
            paragraphs = [blk.strip() for blk in raw.split("\n\n") if blk.strip()]
            if len(paragraphs) <= 1:
                paragraphs = [line.strip() for line in raw.splitlines() if line.strip()]
            documents.extend(paragraphs)
        else:
            with file_path.open("r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        record = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid JSON in {file_path} at line {line_num}: {exc}"
                        ) from exc
                    if not isinstance(record, dict):
                        raise ValueError(
                            f"Expected JSON object in {file_path} at line {line_num}"
                        )
                    text = _extract_text_field(record, file_path, line_num)
                    if text:
                        documents.append(text)

    validate_documents(documents)
    return documents


def _extract_text_field(record: Dict[str, object], file_path: Path, line_num: int) -> str:
    if "text" in record and isinstance(record["text"], str):
        return record["text"].strip()
    if "content" in record and isinstance(record["content"], str):
        return record["content"].strip()
    if "prompt" in record and "completion" in record:
        return f"{record['prompt']}\n{record['completion']}".strip()
    raise ValueError(
        f"JSONL record at {file_path}:{line_num} must contain 'text', 'content', or 'prompt'+'completion'."
    )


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

        # Concatenate tokens per split with BOS/EOS boundaries, never mixing train and val docs.
        stream: List[int] = []
        for doc in documents:
            doc_ids = tokenizer.encode(doc, add_bos=True, add_eos=True)
            if len(doc_ids) >= 2:
                stream.extend(doc_ids)

        if len(stream) < 2:
            raise ValueError("Tokenized document stream is too short to form training pairs.")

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
) -> Tuple[LanguageModelingDataset, LanguageModelingDataset, Dict[str, int]]:
    """Load documents, split at document level, and build train/val datasets."""
    docs = load_documents_from_path(dataset_path)
    train_docs, val_docs = split_documents(docs, val_split=val_split, seed=seed)
    train_ds = LanguageModelingDataset(train_docs, tokenizer, context_length=context_length)
    val_ds = LanguageModelingDataset(val_docs, tokenizer, context_length=context_length)
    stats = {
        "total_documents": len(docs),
        "train_documents": len(train_docs),
        "val_documents": len(val_docs),
        "train_sequences": len(train_ds),
        "val_sequences": len(val_ds),
    }
    return train_ds, val_ds, stats

