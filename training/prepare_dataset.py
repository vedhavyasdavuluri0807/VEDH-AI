"""Modular streaming dataset preparation, cleaning, deduplication, and provenance engine."""

from __future__ import annotations

import bz2
import csv
import ctypes
import hashlib
import html
import json
import os
import random
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

from vedh.tokenizer import ByteLevelBPETokenizer


SUPPORTED_EXTENSIONS = {".txt", ".jsonl", ".csv", ".md", ".xml.bz2", ".bz2"}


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
    near_dup_window: int = 500
    unicode_normalization: str = "NFC"
    dataset_tier: str = "demonstration"  # "demonstration" or "production"
    license_name: str = "Apache-2.0"
    attribution: str = "Original VEDH-AI local demonstration corpus"
    language: str = "en"
    streaming_mode: bool = False
    token_budget: Optional[int] = None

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
    streaming_mode: bool
    raw_documents: int
    skipped_non_article_or_redirect: int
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
    unique_words: int
    peak_ram_mb: float
    output_disk_mb: float
    token_counts: Dict[str, int] = field(default_factory=dict)
    script_distribution: Dict[str, int] = field(default_factory=dict)
    format_distribution: Dict[str, int] = field(default_factory=dict)
    sample_articles: List[Dict[str, Any]] = field(default_factory=list)
    elapsed_seconds: float = 0.0


def _get_process_rss_mb() -> float:
    """Measure current process RSS memory in MiB without external packages."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        current = ctypes.WinDLL("kernel32").GetCurrentProcess
        current.restype = ctypes.c_void_p
        memory_info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        memory_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
        if memory_info(current(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 ** 2), 2)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return 0.0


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


def _strip_nested_braces(text: str) -> str:
    """Remove nested {{templates}} and {|tables|} cleanly using brace depth tracking."""
    out: List[str] = []
    depth_template = 0
    depth_table = 0
    i = 0
    n = len(text)
    while i < n:
        two = text[i : i + 2]
        if two == "{|":
            depth_table += 1
            i += 2
            continue
        if two == "|}" and depth_table > 0:
            depth_table -= 1
            i += 2
            continue
        if two == "{{":
            depth_template += 1
            i += 2
            continue
        if two == "}}" and depth_template > 0:
            depth_template -= 1
            i += 2
            continue
        if depth_template == 0 and depth_table == 0:
            out.append(text[i])
        i += 1
    return "".join(out)


_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_REF_TAG_RE = re.compile(r"<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>", re.DOTALL | re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_FILE_LINK_RE = re.compile(
    r"\[\[(?:File|Image|Category|Media|Special|Wikipedia|Template|Help|Portal|Module):[^\]]*\]\]",
    re.IGNORECASE,
)
_EXT_LINK_RE = re.compile(r"\[https?://[^\s\]]+\s*([^\]]*)\]")
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
_HEADING_RE = re.compile(r"^=+\s*(.*?)\s*=+$", re.MULTILINE)
_NON_PROSE_SECTIONS_RE = re.compile(
    r"\n==+\s*(?:References|External links|See also|Related pages|Other websites|Sources|Notes)\s*==+.*$",
    re.IGNORECASE | re.DOTALL,
)


def _clean_mediawiki_markup(text: str) -> str:
    """Clean MediaWiki XML article markup into plain prose."""
    if not text:
        return ""
    stripped_start = text.lstrip()
    if stripped_start.lower().startswith("#redirect"):
        return ""
    text = html.unescape(text)
    text = _HTML_COMMENT_RE.sub(" ", text)
    text = _REF_TAG_RE.sub(" ", text)
    text = _NON_PROSE_SECTIONS_RE.sub("", text)
    text = _strip_nested_braces(text)
    # Run twice for nested File/Image links containing inner [[links]]
    text = _FILE_LINK_RE.sub(" ", text)
    text = _FILE_LINK_RE.sub(" ", text)
    text = _EXT_LINK_RE.sub(r"\1", text)
    text = _WIKI_LINK_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = text.replace("'''", "").replace("''", "")
    text = _HEADING_RE.sub(r"\1", text)
    # Remove remaining wiki list/table line markers
    cleaned_lines: List[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            cleaned_lines.append("")
            continue
        if s.startswith(("|-", "|+", "!", "|", "__")):
            continue
        if s.startswith(("*", "#", ":", ";")):
            s = s.lstrip("*#:; ").strip()
        if s:
            cleaned_lines.append(s)
    return "\n".join(cleaned_lines)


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


def _resolve_input_files(input_path: str | Path) -> List[Path]:
    target = Path(input_path)
    if not target.exists():
        raise FileNotFoundError(f"Dataset input path not found: {target}")

    def _is_supported(p: Path) -> bool:
        name = p.name.lower()
        return p.is_file() and (
            p.suffix.lower() in {".txt", ".jsonl", ".csv", ".md", ".bz2"}
            or name.endswith(".xml.bz2")
        )

    if target.is_dir():
        files = sorted([p for p in target.rglob("*") if _is_supported(p)])
        if not files:
            raise ValueError(f"No supported dataset files found in {target}")
        return files

    if not _is_supported(target):
        raise ValueError(f"Unsupported file format: {target.name}")
    return [target]


def stream_raw_documents(
    input_path: str | Path,
    default_language: str = "en",
    counters: Optional[Dict[str, int]] = None,
) -> Iterator[RawDocument]:
    """Stream documents one-by-one from disk without loading full corpora into RAM."""
    files = _resolve_input_files(input_path)
    if counters is not None:
        counters.setdefault("skipped_non_article_or_redirect", 0)
        counters.setdefault("raw_pages_seen", 0)

    for file_path in files:
        lower_name = file_path.name.lower()
        ext = file_path.suffix.lower()

        if lower_name.endswith(".xml.bz2"):
            with bz2.open(file_path, "rb") as stream:
                idx = 0
                root: Optional[ET.Element] = None
                for event, elem in ET.iterparse(stream, events=("start", "end")):
                    if root is None and event == "start":
                        root = elem
                        continue
                    if event != "end":
                        continue
                    tag = elem.tag.rsplit("}", 1)[-1]
                    if tag == "page":
                        if counters is not None:
                            counters["raw_pages_seen"] += 1
                        ns_elem = elem.find("{*}ns")
                        redirect_elem = elem.find("{*}redirect")
                        if (ns_elem is not None and (ns_elem.text or "").strip() != "0") or redirect_elem is not None:
                            if counters is not None:
                                counters["skipped_non_article_or_redirect"] += 1
                            elem.clear()
                            if root is not None:
                                root.clear()
                            continue

                        text_elem = elem.find(".//{*}revision/{*}text")
                        title_elem = elem.find("{*}title")
                        raw_wiki = text_elem.text if text_elem is not None else ""
                        if not raw_wiki or raw_wiki.lstrip().lower().startswith("#redirect"):
                            if counters is not None:
                                counters["skipped_non_article_or_redirect"] += 1
                            elem.clear()
                            if root is not None:
                                root.clear()
                            continue

                        idx += 1
                        title = (title_elem.text or "").strip() if title_elem is not None else ""
                        body = _clean_mediawiki_markup(raw_wiki)
                        combined = f"{title}\n{body}".strip() if (title and body) else body
                        yield RawDocument(
                            text=combined,
                            source_file=str(file_path),
                            source_format="xml.bz2",
                            source_record_id=f"page_{idx}",
                            language=default_language,
                        )
                        elem.clear()
                        if root is not None:
                            root.clear()
        elif ext == ".bz2":
            with bz2.open(file_path, "rt", encoding="utf-8", errors="replace") as f:
                buf: List[str] = []
                idx = 0
                for line in f:
                    if not line.strip():
                        if buf:
                            idx += 1
                            yield RawDocument(
                                text="\n".join(buf),
                                source_file=str(file_path),
                                source_format="bz2_txt",
                                source_record_id=f"block_{idx}",
                                language=default_language,
                            )
                            buf.clear()
                    else:
                        buf.append(line.rstrip("\r\n"))
                if buf:
                    idx += 1
                    yield RawDocument(
                        text="\n".join(buf),
                        source_file=str(file_path),
                        source_format="bz2_txt",
                        source_record_id=f"block_{idx}",
                        language=default_language,
                    )
        elif ext == ".txt":
            with file_path.open("r", encoding="utf-8") as f:
                buf = []
                idx = 0
                saw_blank = False
                for line in f:
                    if not line.strip():
                        saw_blank = True
                        if buf:
                            idx += 1
                            yield RawDocument(
                                text="\n".join(buf),
                                source_file=str(file_path),
                                source_format="txt",
                                source_record_id=f"block_{idx}",
                                language=default_language,
                            )
                            buf.clear()
                    else:
                        buf.append(line.rstrip("\r\n"))
                if buf:
                    if not saw_blank and len(buf) > 1:
                        for line_i, single in enumerate(buf, start=1):
                            yield RawDocument(
                                text=single,
                                source_file=str(file_path),
                                source_format="txt",
                                source_record_id=f"line_{line_i}",
                                language=default_language,
                            )
                    else:
                        idx += 1
                        yield RawDocument(
                            text="\n".join(buf),
                            source_file=str(file_path),
                            source_format="txt",
                            source_record_id=f"block_{idx}",
                            language=default_language,
                        )
        elif ext == ".md":
            raw = _strip_markdown_frontmatter(file_path.read_text(encoding="utf-8"))
            sections = [sec for sec in re.split(r"\n(?=#+\s)|\n{2,}", raw)]
            for idx, sec in enumerate(sections, start=1):
                yield RawDocument(
                    text=sec,
                    source_file=str(file_path),
                    source_format="md",
                    source_record_id=f"section_{idx}",
                    language=default_language,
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
                    yield RawDocument(
                        text=text,
                        source_file=str(file_path),
                        source_format="jsonl",
                        source_record_id=str(obj.get("id", f"line_{line_num}")),
                        language=str(obj.get("language", default_language)),
                        license_name=obj.get("license"),
                    )
        elif ext == ".csv":
            with file_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                for row_num, row in enumerate(reader, start=1):
                    text = _extract_csv_text(row, file_path, row_num)
                    yield RawDocument(
                        text=text,
                        source_file=str(file_path),
                        source_format="csv",
                        source_record_id=str(row.get("id", f"row_{row_num}")),
                        language=str(row.get("language") or default_language),
                        license_name=row.get("license") or None,
                    )


def load_raw_documents(
    input_path: str | Path,
    default_language: str = "en",
) -> Tuple[List[RawDocument], List[Dict[str, str]]]:
    """Load raw documents into memory along with file SHA-256 provenance."""
    files = _resolve_input_files(input_path)
    provenance_files = [
        {
            "path": str(fp),
            "format": fp.suffix.lower().lstrip("."),
            "sha256": _sha256_file(fp),
        }
        for fp in files
    ]
    return list(stream_raw_documents(input_path, default_language=default_language)), provenance_files


def _deterministic_hash_split(content_hash: str, cfg: PreparationConfig) -> str:
    """Assign train/val/test split purely from content hash + seed for O(1)-RAM streaming."""
    digest = hashlib.sha256(f"{cfg.seed}:{content_hash}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") / float(2**32)
    if bucket < cfg.train_split:
        return "train"
    if bucket < (cfg.train_split + cfg.val_split):
        return "val"
    return "test"


def prepare_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    prep_config: Optional[PreparationConfig] = None,
    tokenizer: Optional[ByteLevelBPETokenizer] = None,
) -> DatasetPreparationReport:
    """Clean, deduplicate, filter, split (train/val/test), and serialize a local dataset."""
    cfg = prep_config or PreparationConfig()
    cfg.validate()
    t0 = time.perf_counter()

    files = _resolve_input_files(input_path)
    provenance_files = [
        {
            "path": str(fp),
            "format": fp.suffix.lower().lstrip("."),
            "sha256": _sha256_file(fp),
        }
        for fp in files
    ]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    stream_counters: Dict[str, int] = {"skipped_non_article_or_redirect": 0, "raw_pages_seen": 0}
    raw_count = 0
    empty_removed = 0
    quality_filtered = 0
    exact_dups = 0
    near_dups = 0

    seen_hashes: set[int] = set()
    seen_fps: set[int] = set()
    # LSH-indexed recent shingle window for O(1) near-duplicate lookup
    recent_shingles: Dict[int, set[str]] = {}
    recent_order: Deque[Tuple[int, List[int]]] = deque()
    lsh_buckets: Dict[int, set[int]] = {}
    unique_word_hashes: set[int] = set()

    script_dist: Dict[str, int] = {}
    format_dist: Dict[str, int] = {}
    total_chars = 0
    total_words = 0
    token_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0} if tokenizer else {}
    split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    sample_articles: List[Dict[str, Any]] = []
    total_tokens_acc = 0
    peak_ram_mb = _get_process_rss_mb()

    def _process_stream() -> Iterator[Dict[str, Any]]:
        nonlocal raw_count, empty_removed, quality_filtered, exact_dups, near_dups
        nonlocal total_chars, total_words, total_tokens_acc, peak_ram_mb

        for doc in stream_raw_documents(
            input_path, default_language=cfg.language, counters=stream_counters
        ):
            raw_count += 1
            if raw_count % 5000 == 0:
                peak_ram_mb = max(peak_ram_mb, _get_process_rss_mb())

            norm = normalize_text(doc.text, form=cfg.unicode_normalization)
            if not norm:
                empty_removed += 1
                continue
            if not _passes_quality_filter(norm, cfg):
                quality_filtered += 1
                continue

            content_hash = _sha256_text(norm)
            hash_int = int(content_hash[:16], 16)
            if hash_int in seen_hashes:
                exact_dups += 1
                continue

            fp = _fingerprint(norm)
            fp_int = int(_sha256_text(fp)[:16], 16)
            if fp_int in seen_fps:
                near_dups += 1
                continue

            shingles = _word_shingles(norm, k=3)
            is_near_dup = False
            band_keys: List[int] = []
            if len(shingles) >= 4:
                # 4 deterministic minhash-like band keys from sorted shingle hashes
                sh_hashes = sorted(hash(s) for s in shingles)
                step_sz = max(1, len(sh_hashes) // 4)
                band_keys = [
                    hash((b_idx, sh_hashes[min(len(sh_hashes) - 1, b_idx * step_sz)]))
                    for b_idx in range(4)
                ]
                candidates: set[int] = set()
                for bk in band_keys:
                    cset = lsh_buckets.get(bk)
                    if cset:
                        candidates.update(cset)
                for cid in candidates:
                    prev = recent_shingles.get(cid)
                    if prev is not None and _jaccard(shingles, prev) >= cfg.near_dup_threshold:
                        is_near_dup = True
                        break
            if is_near_dup:
                near_dups += 1
                continue

            seen_hashes.add(hash_int)
            seen_fps.add(fp_int)
            if len(shingles) >= 4:
                doc_seq = raw_count
                recent_shingles[doc_seq] = shingles
                for bk in band_keys:
                    if bk not in lsh_buckets:
                        lsh_buckets[bk] = set()
                    lsh_buckets[bk].add(doc_seq)
                recent_order.append((doc_seq, band_keys))
                if len(recent_order) > cfg.near_dup_window:
                    old_id, old_bks = recent_order.popleft()
                    recent_shingles.pop(old_id, None)
                    for obk in old_bks:
                        bset = lsh_buckets.get(obk)
                        if bset is not None:
                            bset.discard(old_id)
                            if not bset:
                                lsh_buckets.pop(obk, None)

            tok_len = 0
            if tokenizer is not None:
                tok_len = len(tokenizer.encode(norm, add_bos=True, add_eos=True))
                if cfg.token_budget is not None and total_tokens_acc + tok_len > cfg.token_budget:
                    if total_tokens_acc > 0:
                        break
                total_tokens_acc += tok_len

            words_list = norm.split()
            for w in words_list:
                unique_word_hashes.add(hash(w.lower()))

            script = detect_script_hint(norm)
            script_dist[script] = script_dist.get(script, 0) + 1
            format_dist[doc.source_format] = format_dist.get(doc.source_format, 0) + 1
            total_chars += len(norm)
            total_words += len(words_list)

            record = {
                "doc_id": content_hash[:16],
                "sha256": content_hash,
                "text": norm,
                "chars": len(norm),
                "words": len(words_list),
                "tokens": tok_len if tokenizer is not None else None,
                "language": doc.language,
                "script": script,
                "license": doc.license_name or cfg.license_name,
                "source_file": doc.source_file,
                "source_format": doc.source_format,
                "source_record_id": doc.source_record_id,
            }
            if len(sample_articles) < 3:
                sample_articles.append(
                    {
                        "doc_id": record["doc_id"],
                        "chars": record["chars"],
                        "words": record["words"],
                        "preview": norm[:350],
                    }
                )
            yield record

    if cfg.streaming_mode:
        split_handles = {
            name: (out_path / f"{name}.jsonl").open("w", encoding="utf-8")
            for name in ("train", "val", "test")
        }
        try:
            for rec in _process_stream():
                split_name = _deterministic_hash_split(rec["sha256"], cfg)
                split_handles[split_name].write(json.dumps(rec, ensure_ascii=False) + "\n")
                split_counts[split_name] += 1
                if tokenizer is not None and rec["tokens"] is not None:
                    token_counts[split_name] += int(rec["tokens"])
        finally:
            for fh in split_handles.values():
                fh.close()
        retained_total = sum(split_counts.values())
        if retained_total < 3 or any(split_counts[s] == 0 for s in ("train", "val", "test")):
            raise ValueError(
                f"Streaming split produced empty split ({split_counts}). Use streaming_mode=False for tiny corpora."
            )
    else:
        cleaned_docs = list(_process_stream())
        retained_total = len(cleaned_docs)
        if retained_total < 3:
            raise ValueError(
                f"Need at least 3 retained documents for train/val/test splits, got {retained_total}."
            )
        rng = random.Random(cfg.seed)
        indices = list(range(retained_total))
        rng.shuffle(indices)

        n_val = max(1, int(round(retained_total * cfg.val_split)))
        n_test = max(1, int(round(retained_total * cfg.test_split)))
        if n_val + n_test >= retained_total:
            n_val = 1
            n_test = 1
        n_train = retained_total - n_val - n_test

        splits = {
            "train": [cleaned_docs[i] for i in indices[:n_train]],
            "val": [cleaned_docs[i] for i in indices[n_train : n_train + n_val]],
            "test": [cleaned_docs[i] for i in indices[n_train + n_val :]],
        }
        for split_name, records in splits.items():
            split_path = out_path / f"{split_name}.jsonl"
            with split_path.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            split_counts[split_name] = len(records)
            if tokenizer is not None:
                token_counts[split_name] = sum(int(r["tokens"] or 0) for r in records)

    peak_ram_mb = max(peak_ram_mb, _get_process_rss_mb())
    split_files: Dict[str, Dict[str, Any]] = {}
    output_bytes = 0
    for split_name in ("train", "val", "test"):
        spath = out_path / f"{split_name}.jsonl"
        output_bytes += spath.stat().st_size
        split_files[split_name] = {
            "path": str(spath),
            "documents": split_counts[split_name],
            "sha256": _sha256_file(spath),
        }

    total_raw_seen = max(raw_count, stream_counters.get("raw_pages_seen", 0))
    elapsed_sec = round(time.perf_counter() - t0, 3)
    output_disk_mb = round(output_bytes / (1024 ** 2), 2)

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
            "raw_documents": total_raw_seen,
            "skipped_non_article_or_redirect": stream_counters["skipped_non_article_or_redirect"],
            "empty_removed": empty_removed,
            "quality_filtered": quality_filtered,
            "exact_duplicates_removed": exact_dups,
            "near_duplicates_removed": near_dups,
            "retained_documents": retained_total,
            "total_chars": total_chars,
            "total_words": total_words,
            "unique_words": len(unique_word_hashes),
            "peak_ram_mb": peak_ram_mb,
            "output_disk_mb": output_disk_mb,
            "token_counts": token_counts if tokenizer is not None else {},
            "script_distribution": script_dist,
            "format_distribution": format_dist,
            "elapsed_seconds": elapsed_sec,
        },
        "sample_articles": sample_articles,
        "splits": split_files,
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return DatasetPreparationReport(
        output_dir=str(out_path),
        manifest_path=str(manifest_path),
        dataset_tier=cfg.dataset_tier,
        license_name=cfg.license_name,
        language=cfg.language,
        streaming_mode=cfg.streaming_mode,
        raw_documents=total_raw_seen,
        skipped_non_article_or_redirect=stream_counters["skipped_non_article_or_redirect"],
        empty_removed=empty_removed,
        quality_filtered=quality_filtered,
        exact_duplicates_removed=exact_dups,
        near_duplicates_removed=near_dups,
        retained_documents=retained_total,
        train_documents=split_counts["train"],
        val_documents=split_counts["val"],
        test_documents=split_counts["test"],
        total_chars=total_chars,
        total_words=total_words,
        unique_words=len(unique_word_hashes),
        peak_ram_mb=peak_ram_mb,
        output_disk_mb=output_disk_mb,
        token_counts=token_counts if tokenizer is not None else {},
        script_distribution=script_dist,
        format_distribution=format_dist,
        sample_articles=sample_articles,
        elapsed_seconds=elapsed_sec,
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


def benchmark_preprocessing_pipeline(
    input_path: str | Path,
    output_dir: str | Path,
    tokenizer: Optional[ByteLevelBPETokenizer] = None,
    streaming_mode: bool = True,
) -> Dict[str, Any]:
    """Benchmark streaming normalization/dedup, JSONL writing, and optional binary tokenization."""
    from training.binary_dataset import write_binary_splits_from_manifest

    cfg = PreparationConfig(streaming_mode=streaming_mode)
    t0 = time.perf_counter()
    report = prepare_dataset(input_path, output_dir, prep_config=cfg, tokenizer=tokenizer)
    prep_sec = max(1e-6, time.perf_counter() - t0)

    bin_sec = 0.0
    bin_stats: Dict[str, Any] = {}
    if tokenizer is not None:
        t1 = time.perf_counter()
        bin_stats = write_binary_splits_from_manifest(report.manifest_path, tokenizer, output_dir)
        bin_sec = round(time.perf_counter() - t1, 4)

    mb_total = report.total_chars / (1024 ** 2)
    return {
        "streaming_mode": streaming_mode,
        "retained_documents": report.retained_documents,
        "total_chars": report.total_chars,
        "prep_seconds": round(prep_sec, 4),
        "prep_docs_per_sec": round(report.retained_documents / prep_sec, 1),
        "prep_mb_per_sec": round(mb_total / prep_sec, 3),
        "binary_tokenize_seconds": bin_sec,
        "binary_splits": bin_stats,
        "bottleneck_stage": "near_dup_shingle_or_tokenization" if tokenizer else "normalization_and_dedup",
    }
