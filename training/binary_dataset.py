"""Memory-mapped binary token storage and Dataset for large-scale offline pretraining."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from vedh.tokenizer import ByteLevelBPETokenizer


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def write_binary_tokens(
    documents: Iterable[str],
    tokenizer: ByteLevelBPETokenizer,
    output_bin_path: str | Path,
    token_budget: Optional[int] = None,
    flush_tokens: int = 100_000,
) -> Dict[str, Any]:
    """Stream-tokenize documents into a flat uint16/uint32 binary file + metadata JSON."""
    bin_path = Path(output_bin_path)
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = bin_path.with_suffix(".meta.json")

    dtype_str = "uint16" if tokenizer.vocab_size <= 65535 else "uint32"
    np_dtype = np.uint16 if dtype_str == "uint16" else np.uint32

    buffer: List[int] = []
    total_tokens = 0
    docs_written = 0
    t0 = time.perf_counter()

    with bin_path.open("wb") as f:
        for doc in documents:
            if not doc:
                continue
            ids = tokenizer.encode(doc, add_bos=True, add_eos=True)
            if len(ids) < 2:
                continue
            if token_budget is not None and total_tokens + len(ids) > token_budget:
                remaining = token_budget - total_tokens
                if remaining >= 2:
                    ids = ids[:remaining]
                else:
                    break
            buffer.extend(ids)
            total_tokens += len(ids)
            docs_written += 1

            if len(buffer) >= flush_tokens:
                np.asarray(buffer, dtype=np_dtype).tofile(f)
                buffer.clear()

            if token_budget is not None and total_tokens >= token_budget:
                break

        if buffer:
            np.asarray(buffer, dtype=np_dtype).tofile(f)
            buffer.clear()

    elapsed = max(1e-9, time.perf_counter() - t0)
    if total_tokens < 2:
        raise ValueError(f"Insufficient tokens ({total_tokens}) written to binary token file {bin_path}.")

    meta = {
        "format": "vedh-bin-tokens-v1",
        "bin_path": str(bin_path),
        "dtype": dtype_str,
        "vocab_size": tokenizer.vocab_size,
        "pad_id": tokenizer.pad_id,
        "bos_id": tokenizer.bos_id,
        "eos_id": tokenizer.eos_id,
        "unk_id": tokenizer.unk_id,
        "total_tokens": total_tokens,
        "documents": docs_written,
        "bin_bytes": bin_path.stat().st_size,
        "sha256": _sha256_file(bin_path),
        "encode_tokens_per_sec": round(total_tokens / elapsed, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def write_binary_splits_from_manifest(
    manifest_path: str | Path,
    tokenizer: ByteLevelBPETokenizer,
    output_dir: Optional[str | Path] = None,
    token_budget: Optional[int] = None,
) -> Dict[str, Any]:
    """Convert prepared train/val/test JSONL splits into memory-mapped .bin files."""
    mpath = Path(manifest_path)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    out_root = Path(output_dir) if output_dir else mpath.parent

    results: Dict[str, Any] = {}
    for split_name, info in manifest.get("splits", {}).items():
        jsonl_path = Path(info["path"])

        def _doc_iter(p: Path = jsonl_path) -> Iterable[str]:
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped:
                        yield json.loads(stripped)["text"]

        budget = token_budget if split_name == "train" else None
        meta = write_binary_tokens(
            documents=_doc_iter(),
            tokenizer=tokenizer,
            output_bin_path=out_root / f"{split_name}.bin",
            token_budget=budget,
        )
        results[split_name] = meta

    manifest["binary_splits"] = {
        k: {
            "bin_path": v["bin_path"],
            "meta_path": str(Path(v["bin_path"]).with_suffix(".meta.json")),
            "total_tokens": v["total_tokens"],
            "sha256": v["sha256"],
        }
        for k, v in results.items()
    }
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return results


class MemoryMappedTokenDataset(Dataset[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Zero-copy NumPy memmap Dataset over pre-tokenized uint16/uint32 binary files."""

    def __init__(
        self,
        bin_path: str | Path,
        context_length: int,
        stride: Optional[int] = None,
        pad_id: int = 0,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.meta_path = self.bin_path.with_suffix(".meta.json")
        if not self.bin_path.exists() or not self.meta_path.exists():
            raise FileNotFoundError(
                f"Binary token file or metadata missing: {self.bin_path} / {self.meta_path}"
            )
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.dtype = np.uint16 if self.meta["dtype"] == "uint16" else np.uint32
        self.total_tokens = int(self.meta["total_tokens"])
        self.pad_id = int(self.meta.get("pad_id", pad_id))
        self.context_length = context_length
        self.stride = stride if stride is not None else context_length

        if self.total_tokens < 2:
            raise ValueError("Binary token file must contain at least 2 tokens.")

        self._mmap = np.memmap(self.bin_path, dtype=self.dtype, mode="r", shape=(self.total_tokens,))
        if self.total_tokens <= context_length + 1:
            self._num_samples = 1
        else:
            self._num_samples = ((self.total_tokens - 2) // self.stride) + 1

    @property
    def unique_tokens(self) -> int:
        return self.total_tokens

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self._num_samples:
            raise IndexError(idx)

        start = idx * self.stride
        end = min(self.total_tokens, start + self.context_length + 1)
        chunk = np.asarray(self._mmap[start:end], dtype=np.int64)

        if len(chunk) < 2:
            start = max(0, self.total_tokens - 2)
            chunk = np.asarray(self._mmap[start : self.total_tokens], dtype=np.int64)

        inp = chunk[:-1]
        tgt = chunk[1:]
        mask = np.ones(len(inp), dtype=np.int64)

        if len(inp) < self.context_length:
            pad_needed = self.context_length - len(inp)
            inp = np.concatenate([inp, np.full(pad_needed, self.pad_id, dtype=np.int64)])
            tgt = np.concatenate([tgt, np.full(pad_needed, self.pad_id, dtype=np.int64)])
            mask = np.concatenate([mask, np.zeros(pad_needed, dtype=np.int64)])

        return (
            torch.from_numpy(inp.copy()),
            torch.from_numpy(tgt.copy()),
            torch.from_numpy(mask.copy()),
        )

