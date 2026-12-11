"""Modular local dataset preparation, cleaning, deduplication, and provenance engine."""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vedh.tokenizer import ByteLevelBPETokenizer


SUPPORTED_EXTENSIONS = {".txt", ".jsonl", ".csv", ".md"}


@dataclass
class PreparationConfig:
    """Rules for cleaning, deduplicating, filtering, and splitting local corpora."""

    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    seed: int = 42
    min_chars: int = 20
    max_chars: int = 100_000
    min_words: int = 4
    min_alpha_ratio: float = 0.45
    near_dup_threshold: float = 0.85
    unicode_normalization: str = "NFC"
    dataset_tier: str = "demonstration"  # "demonstration" or "production"
    license_name: str = "Apache-2.0"
    attribution: str = "Original VEDH-AI local demonstration corpus"
    language: str = "en"

    def validate(self) -> None:
        total = round(self.train_split + self.val_split + self.test_split, 6)
        if abs(total - 1.0) > 1e-4:
            raise ValueError(
                f"train_split + val_split + test_split must sum to 1.0, got {total}"
            )
        if min(self.train_split, self.val_split, self.test_split) <= 0.0:
            raise ValueError("All split fractions must be strictly positive.")
        if self.unicode_normalization not in {"NFC", "NFKC", "NFD", "NFKD"}:
            raise ValueError(f"Unsupported normalization form: {self.unicode_normalization}")
        if self.dataset_tier not in {"demonstration", "production"}:
            raise ValueError("dataset_tier must be 'demonstration' or 'production'")


@dataclass
class RawDocument:
    """Document extracted with provenance metadata prior to cleaning."""

    text: str
    source_file: str
    source_format: str
    source_record_id: str
    language: str = "en"
    license_name: Optional[str] = None


@dataclass
class DatasetPreparationReport:
    """Statistics, split counts, and integrity metadata from dataset preparation."""

    output_dir: str
    manifest_path: str
    dataset_tier: str
    license_name: str
    language: str
    raw_documents: int
    empty_removed: int
    quality_filtered: int
    exact_duplicates_removed: int
    near_duplicates_removed: int
    retained_documents: int
    train_documents: int
    val_documents: int
    test_documents: int
    total_chars: int
    total_words: int
    token_counts: Dict[str, int] = field(default_factory=dict)
    script_distribution: Dict[str, int] = field(default_factory=dict)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def normalize_text(text: str, form: str = "NFC") -> str:
    """Normalize Unicode, line endings, control characters, and redundant whitespace."""
    normalized = unicodedata.normalize(form, text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    # Remove non-printable control characters while keeping newline and tab
    cleaned_chars = [
        ch
        for ch in normalized
        if ch in {"\n", "\t"} or unicodedata.category(ch)[0] != "C"
    ]
    cleaned = "".join(cleaned_chars)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    lines = [line.strip() for line in cleaned.split("\n")]
    return "\n".join(lines).strip()


def _strip_markdown_frontmatter(text: str) -> str:
    if text.startswith("---\n"):
        end_idx = text.find("\n---\n", 4)
        if end_idx != -1:
            return text[end_idx + 5 :]
    return text


def detect_script_hint(text: str) -> str:
    """Lightweight Unicode script classifier for English & future multilingual auditing."""
    latin = 0
    non_latin_alpha = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if ord(ch) < 0x0250:
            latin += 1
        else:
            non_latin_alpha += 1
    if latin == 0 and non_latin_alpha == 0:
        return "other"
    if non_latin_alpha > latin:
        return "multilingual_unicode"
    return "latin"


def _passes_quality_filter(text: str, cfg: PreparationConfig) -> bool:
    if len(text) < cfg.min_chars or len(text) > cfg.max_chars:
        return False
    words = text.split()
    if len(words) < cfg.min_words:
        return False
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return False
    alpha_count = sum(1 for ch in non_ws if ch.isalpha())
    if (alpha_count / len(non_ws)) < cfg.min_alpha_ratio:
        return False
    return True


def _fingerprint(text: str) -> str:
    lowered = re.sub(r"[^\w\s]", "", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", lowered).strip()


def _word_shingles(text: str, k: int = 3) -> set[str]:
    words = _fingerprint(text).split()
    if len(words) <= k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _extract_jsonl_text(record: Dict[str, Any], file_path: Path, line_num: int) -> str:
    if isinstance(record.get("text"), str):
        return record["text"]
    if isinstance(record.get("content"), str):
        return record["content"]
    if "prompt" in record and "completion" in record:
        return f"{record['prompt']}\n{record['completion']}"
    raise ValueError(
        f"JSONL record at {file_path}:{line_num} must contain 'text', 'content', or 'prompt'+'completion'."
    )


def _extract_csv_text(row: Dict[str, str], file_path: Path, row_num: int) -> str:
    for col in ("text", "content", "document", "body"):
        if col in row and row[col] is not None:
            return str(row[col])
    if "prompt" in row and "completion" in row:
        return f"{row['prompt']}\n{row['completion']}"
    raise ValueError(
        f"CSV row {row_num} in {file_path} must contain one of text/content/document/body or prompt+completion."
    )


def load_raw_documents(input_path: str | Path, default_language: str = "en") -> Tuple[List[RawDocument], List[Dict[str, str]]]:
    """Load documents from .txt, .jsonl, .csv, or .md files with file provenance."""
    target = Path(input_path)
    if not target.exists():
        raise FileNotFoundError(f"Dataset input path not found: {target}")

    if target.is_dir():
        files = sorted(
            [p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
        )
        if not files:
            raise ValueError(
                f"No supported dataset files ({sorted(SUPPORTED_EXTENSIONS)}) found in {target}"
            )
    else:
        if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported extension '{target.suffix}'. Expected one of {sorted(SUPPORTED_EXTENSIONS)}."
            )
        files = [target]

    raw_docs: List[RawDocument] = []
    provenance_files: List[Dict[str, str]] = []

    for file_path in files:
        ext = file_path.suffix.lower()
        provenance_files.append(
            {
                "path": str(file_path),
                "format": ext.lstrip("."),
                "sha256": _sha256_file(file_path),
            }
        )
        if ext == ".txt":
            raw = file_path.read_text(encoding="utf-8")
            blocks = [blk for blk in raw.split("\n\n") if blk.strip()]
            if len(blocks) <= 1:
                blocks = [ln for ln in raw.splitlines()]
            for idx, blk in enumerate(blocks, start=1):
                raw_docs.append(
                    RawDocument(
                        text=blk,
                        source_file=str(file_path),
                        source_format="txt",
                        source_record_id=f"block_{idx}",
                        language=default_language,
                    )
                )
        elif ext == ".md":
            raw = _strip_markdown_frontmatter(file_path.read_text(encoding="utf-8"))
            sections = [sec for sec in re.split(r"\n(?=#+\s)|\n{2,}", raw)]
            for idx, sec in enumerate(sections, start=1):
                raw_docs.append(
                    RawDocument(
                        text=sec,
                        source_file=str(file_path),
                        source_format="md",
                        source_record_id=f"section_{idx}",
                        language=default_language,
                    )
                )
        elif ext == ".jsonl":
            with file_path.open("r", encoding="utf-8") as f:
                for line_num, line in enumerate(f, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    obj = json.loads(stripped)
                    if not isinstance(obj, dict):
                        raise ValueError(f"Expected JSON object in {file_path}:{line_num}")
                    text = _extract_jsonl_text(obj, file_path, line_num)
                    raw_docs.append(
                        RawDocument(
                            text=text,
                            source_file=str(file_path),
                            source_format="jsonl",
                            source_record_id=str(obj.get("id", f"line_{line_num}")),
                            language=str(obj.get("language", default_language)),
                            license_name=obj.get("license"),
                        )
                    )
        elif ext == ".csv":
            with file_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row_num, row in enumerate(reader, start=1):
                    text = _extract_csv_text(row, file_path, row_num)
                    raw_docs.append(
                        RawDocument(
                            text=text,
                            source_file=str(file_path),
                            source_format="csv",
                            source_record_id=str(row.get("id", f"row_{row_num}")),
                            language=str(row.get("language") or default_language),
                            license_name=row.get("license") or None,
                        )
                    )

    return raw_docs, provenance_files


def prepare_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    prep_config: Optional[PreparationConfig] = None,
    tokenizer: Optional[ByteLevelBPETokenizer] = None,
) -> DatasetPreparationReport:
    """Clean, deduplicate, filter, split (train/val/test), and serialize a local dataset."""
    cfg = prep_config or PreparationConfig()
    cfg.validate()

    raw_docs, provenance_files = load_raw_documents(input_path, default_language=cfg.language)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    empty_removed = 0
    quality_filtered = 0
    exact_dups = 0
    near_dups = 0

    seen_hashes: set[str] = set()
    seen_fingerprints: set[str] = set()
    seen_shingles: List[set[str]] = []
    cleaned_docs: List[Dict[str, Any]] = []
    script_dist: Dict[str, int] = {}

    for doc in raw_docs:
        norm = normalize_text(doc.text, form=cfg.unicode_normalization)
        if not norm:
            empty_removed += 1
            continue
        if not _passes_quality_filter(norm, cfg):
            quality_filtered += 1
            continue

        content_hash = _sha256_text(norm)
        if content_hash in seen_hashes:
            exact_dups += 1
            continue

        fp = _fingerprint(norm)
        if fp in seen_fingerprints:
            near_dups += 1
            continue

        shingles = _word_shingles(norm, k=3)
        is_near_dup = False
        if len(shingles) >= 4:
            for prev in seen_shingles:
                if _jaccard(shingles, prev) >= cfg.near_dup_threshold:
                    is_near_dup = True
                    break
        if is_near_dup:
            near_dups += 1
            continue

        seen_hashes.add(content_hash)
        seen_fingerprints.add(fp)
        if len(shingles) >= 4:
            seen_shingles.append(shingles)

        script = detect_script_hint(norm)
        script_dist[script] = script_dist.get(script, 0) + 1

        cleaned_docs.append(
            {
                "doc_id": content_hash[:16],
                "sha256": content_hash,
                "text": norm,
                "chars": len(norm),
                "words": len(norm.split()),
                "language": doc.language,
                "script": script,
                "license": doc.license_name or cfg.license_name,
                "source_file": doc.source_file,
                "source_format": doc.source_format,
                "source_record_id": doc.source_record_id,
            }
        )

    if len(cleaned_docs) < 3:
        raise ValueError(
            f"Need at least 3 retained documents for train/val/test splits, got {len(cleaned_docs)}."
        )

    rng = random.Random(cfg.seed)
    indices = list(range(len(cleaned_docs)))
    rng.shuffle(indices)

    n_total = len(cleaned_docs)
    n_val = max(1, int(round(n_total * cfg.val_split)))
    n_test = max(1, int(round(n_total * cfg.test_split)))
    if n_val + n_test >= n_total:
        n_val = 1
        n_test = 1
    n_train = n_total - n_val - n_test

    splits = {
        "train": [cleaned_docs[i] for i in indices[:n_train]],
        "val": [cleaned_docs[i] for i in indices[n_train : n_train + n_val]],
        "test": [cleaned_docs[i] for i in indices[n_train + n_val :]],
    }

    split_files: Dict[str, Dict[str, Any]] = {}
    token_counts: Dict[str, int] = {}

    for split_name, records in splits.items():
        split_path = out_path / f"{split_name}.jsonl"
        with split_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        split_files[split_name] = {
            "path": str(split_path),
            "documents": len(records),
            "sha256": _sha256_file(split_path),
        }
        if tokenizer is not None:
            token_counts[split_name] = sum(
                len(tokenizer.encode(rec["text"], add_bos=True, add_eos=True))
                for rec in records
            )

    total_chars = sum(d["chars"] for d in cleaned_docs)
    total_words = sum(d["words"] for d in cleaned_docs)

    manifest = {
        "format": "vedh-dataset-manifest-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_tier": cfg.dataset_tier,
        "provenance": {
            "input_path": str(input_path),
            "source_files": provenance_files,
        },
        "licensing": {
            "license": cfg.license_name,
            "attribution": cfg.attribution,
            "language": cfg.language,
        },
        "preparation_config": asdict(cfg),
        "statistics": {
            "raw_documents": len(raw_docs),
            "empty_removed": empty_removed,
            "quality_filtered": quality_filtered,
            "exact_duplicates_removed": exact_dups,
            "near_duplicates_removed": near_dups,
            "retained_documents": len(cleaned_docs),
            "total_chars": total_chars,
            "total_words": total_words,
            "token_counts": token_counts,
            "script_distribution": script_dist,
        },
        "splits": split_files,
    }
    manifest_path = out_path / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return DatasetPreparationReport(
        output_dir=str(out_path),
        manifest_path=str(manifest_path),
        dataset_tier=cfg.dataset_tier,
        license_name=cfg.license_name,
        language=cfg.language,
        raw_documents=len(raw_docs),
        empty_removed=empty_removed,
        quality_filtered=quality_filtered,
        exact_duplicates_removed=exact_dups,
        near_duplicates_removed=near_dups,
        retained_documents=len(cleaned_docs),
        train_documents=len(splits["train"]),
        val_documents=len(splits["val"]),
        test_documents=len(splits["test"]),
        total_chars=total_chars,
        total_words=total_words,
        token_counts=token_counts,
        script_distribution=script_dist,
    )


def verify_prepared_dataset(manifest_path: str | Path) -> Dict[str, Any]:
    """Verify SHA-256 checksums, license metadata, and zero split leakage."""
    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    if manifest.get("format") != "vedh-dataset-manifest-v1":
        raise ValueError(f"Unsupported manifest format: {manifest.get('format')}")
    if not manifest.get("licensing", {}).get("license"):
        raise ValueError("Manifest is missing required license metadata.")

    split_hashes: Dict[str, set[str]] = {}
    for split_name, info in manifest["splits"].items():
        spath = Path(info["path"])
        if not spath.exists():
            raise FileNotFoundError(f"Split file missing: {spath}")
        actual_sha = _sha256_file(spath)
        if actual_sha != info["sha256"]:
            raise ValueError(
                f"Checksum mismatch for split '{split_name}': expected {info['sha256']}, got {actual_sha}"
            )
        hashes: set[str] = set()
        with spath.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    hashes.add(rec["sha256"])
        split_hashes[split_name] = hashes

    train_val_overlap = len(split_hashes.get("train", set()) & split_hashes.get("val", set()))
    train_test_overlap = len(split_hashes.get("train", set()) & split_hashes.get("test", set()))
    val_test_overlap = len(split_hashes.get("val", set()) & split_hashes.get("test", set()))

    if train_val_overlap or train_test_overlap or val_test_overlap:
        raise ValueError(
            f"Document leakage detected across splits: "
            f"train∩val={train_val_overlap}, train∩test={train_test_overlap}, val∩test={val_test_overlap}"
        )

    return {
        "verified": True,
        "dataset_tier": manifest.get("dataset_tier"),
        "license": manifest["licensing"]["license"],
        "splits": {k: len(v) for k, v in split_hashes.items()},
        "overlap": 0,
    }

