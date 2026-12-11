"""Tokenizer quality evaluation and vocabulary-size benchmarking."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from training.dataset import load_documents_from_path, split_documents
from vedh.config import TokenizerConfig
from vedh.tokenizer import ByteLevelBPETokenizer


UNICODE_TEST_SAMPLES: List[str] = [
    "Standard English text with numbers 12345 and punctuation: hello, world!",
    "Accented Latin: café naïve résumé Zürich São Paulo",
    "Devanagari & Greek: नमस्ते भारत α + β = γ Δθ",
    "Symbols & Emoji: ≥ ≤ ≠ → 🚀 ⚙️ 🧠",
    "Whitespace & Code:\n\tdef forward(x):\n\t    return x * 0.5\n",
]


@dataclass
class TokenizerEvaluationReport:
    """Measured quality, speed, compression, and round-trip metrics for a tokenizer."""

    vocab_size: int
    merges_learned: int
    eval_documents: int
    total_chars: int
    total_utf8_bytes: int
    total_words: int
    total_tokens: int
    unique_tokens_used: int
    vocab_utilization: float
    avg_tokens_per_word: float
    compression_ratio_bytes_per_token: float
    compression_ratio_chars_per_token: float
    unk_token_count: int
    unk_token_frequency: float
    unicode_round_trip_accuracy: float
    encode_tokens_per_sec: float
    elapsed_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_tokenizer(
    tokenizer: ByteLevelBPETokenizer,
    eval_documents: Sequence[str],
    extra_unicode_samples: Optional[Sequence[str]] = None,
) -> TokenizerEvaluationReport:
    """Measure vocabulary utilization, compression, round-trip accuracy, UNK rate, and speed."""
    if not eval_documents:
        raise ValueError("eval_documents must be non-empty.")

    total_chars = 0
    total_bytes = 0
    total_words = 0
    total_tokens = 0
    unk_count = 0
    used_ids: set[int] = set()

    t0 = time.perf_counter()
    for doc in eval_documents:
        total_chars += len(doc)
        total_bytes += len(doc.encode("utf-8"))
        total_words += len(doc.split())
        ids = tokenizer.encode(doc, add_bos=False, add_eos=False)
        total_tokens += len(ids)
        for tid in ids:
            used_ids.add(tid)
            if tid == tokenizer.unk_id:
                unk_count += 1
    elapsed = max(1e-9, time.perf_counter() - t0)

    unicode_pool = list(eval_documents) + list(extra_unicode_samples or UNICODE_TEST_SAMPLES)
    exact_matches = 0
    for sample in unicode_pool:
        encoded = tokenizer.encode(sample, add_bos=False, add_eos=False)
        decoded = tokenizer.decode(encoded, skip_special_tokens=True)
        if decoded == sample:
            exact_matches += 1

    vocab_size = max(1, tokenizer.vocab_size)
    return TokenizerEvaluationReport(
        vocab_size=tokenizer.vocab_size,
        merges_learned=len(tokenizer.merges),
        eval_documents=len(eval_documents),
        total_chars=total_chars,
        total_utf8_bytes=total_bytes,
        total_words=total_words,
        total_tokens=total_tokens,
        unique_tokens_used=len(used_ids),
        vocab_utilization=round(len(used_ids) / vocab_size, 4),
        avg_tokens_per_word=round(total_tokens / max(1, total_words), 4),
        compression_ratio_bytes_per_token=round(total_bytes / max(1, total_tokens), 4),
        compression_ratio_chars_per_token=round(total_chars / max(1, total_tokens), 4),
        unk_token_count=unk_count,
        unk_token_frequency=round(unk_count / max(1, total_tokens), 6),
        unicode_round_trip_accuracy=round(exact_matches / max(1, len(unicode_pool)), 4),
        encode_tokens_per_sec=round(total_tokens / elapsed, 1),
        elapsed_ms=round(elapsed * 1000.0, 3),
    )


def benchmark_tokenizer_vocab_sizes(
    dataset_path: str | Path,
    vocab_sizes: Sequence[int] = (1024, 2048, 4096),
    min_frequency: int = 2,
    val_split: float = 0.2,
    seed: int = 42,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Train and evaluate BPE tokenizers across vocab sizes strictly on train/val splits."""
    target = Path(dataset_path)
    if target.is_file() and target.name == "manifest.json":
        manifest = json.loads(target.read_text(encoding="utf-8"))
        train_docs = load_documents_from_path(manifest["splits"]["train"]["path"])
        eval_docs = load_documents_from_path(manifest["splits"]["val"]["path"])
    else:
        docs = load_documents_from_path(target)
        train_docs, eval_docs = split_documents(docs, val_split=val_split, seed=seed)

    results: List[Dict[str, Any]] = []
    for target_vocab in vocab_sizes:
        cfg = TokenizerConfig(vocab_size=target_vocab, min_frequency=min_frequency)
        tok = ByteLevelBPETokenizer(cfg)
        t_train0 = time.perf_counter()
        train_stats = tok.train(train_docs, vocab_size=target_vocab, min_frequency=min_frequency)
        train_sec = round(time.perf_counter() - t_train0, 3)

        eval_report = evaluate_tokenizer(tok, eval_docs)
        results.append(
            {
                "target_vocab_size": target_vocab,
                "actual_vocab_size": tok.vocab_size,
                "saturated_early": tok.vocab_size < target_vocab,
                "train_seconds": train_sec,
                "train_stats": train_stats,
                "evaluation": eval_report.to_dict(),
            }
        )

    # Recommend largest non-saturated vocab size with highest compression, or smallest matching actual size
    non_saturated = [r for r in results if not r["saturated_early"]]
    if non_saturated:
        best = max(
            non_saturated,
            key=lambda r: (
                r["evaluation"]["compression_ratio_bytes_per_token"],
                r["evaluation"]["vocab_utilization"],
            ),
        )
        reason = (
            f"Vocab {best['actual_vocab_size']} reaches target capacity without saturating on the "
            f"training split and achieves {best['evaluation']['compression_ratio_bytes_per_token']} bytes/token."
        )
    else:
        best = min(results, key=lambda r: abs(r["target_vocab_size"] - r["actual_vocab_size"]))
        reason = (
            f"The local training corpus saturated at {best['actual_vocab_size']} tokens before reaching "
            f"larger ceilings; vocab {best['target_vocab_size']} avoids unused embedding capacity."
        )

    report = {
        "dataset_path": str(dataset_path),
        "train_documents": len(train_docs),
        "eval_documents": len(eval_docs),
        "min_frequency": min_frequency,
        "results": results,
        "recommended_target_vocab_size": best["target_vocab_size"],
        "recommendation_reason": reason,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

