"""Tests for the custom byte-level BPE tokenizer."""

from pathlib import Path

from vedh.config import TokenizerConfig
from vedh.tokenizer import ByteLevelBPETokenizer


def test_tokenizer_round_trip_and_determinism(tmp_path: Path) -> None:
    corpus = [
        "VEDH-AI builds a decoder-only transformer from scratch.",
        "Byte pair encoding learns deterministic subword merges.",
        "Training locally preserves privacy and offline reliability.",
    ]
    cfg = TokenizerConfig(vocab_size=320, min_frequency=1)

    tok_a = ByteLevelBPETokenizer(cfg)
    tok_b = ByteLevelBPETokenizer(TokenizerConfig(vocab_size=320, min_frequency=1))
    stats_a = tok_a.train(corpus)
    stats_b = tok_b.train(corpus)

    assert stats_a == stats_b
    assert tok_a.merges == tok_b.merges
    assert tok_a.token_to_id == tok_b.token_to_id

    sample = "VEDH-AI builds deterministic merges!"
    ids = tok_a.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok_a.bos_id
    assert ids[-1] == tok_a.eos_id
    decoded = tok_a.decode(ids, skip_special_tokens=True)
    assert decoded == sample

    save_path = tmp_path / "tokenizer.json"
    tok_a.save(save_path)
    loaded = ByteLevelBPETokenizer.load(save_path)
    assert loaded.encode(sample) == tok_a.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == sample


def test_tokenizer_unicode_and_special_tokens() -> None:
    cfg = TokenizerConfig(vocab_size=300, min_frequency=1)
    tok = ByteLevelBPETokenizer(cfg)
    tok.train(["Hello world! Unicode test: नमस्ते, café, αβγ, 🚀."])

    unicode_samples = [
        "café naïve résumé",
        "नमस्ते भारत",
        "α + β = γ 🚀",
        "Line1\nLine2\tTabbed",
        "snake_case_and_dunder__init__",
    ]
    for text in unicode_samples:
        ids = tok.encode(text, add_bos=False, add_eos=False)
        assert len(ids) > 0
        assert tok.decode(ids, skip_special_tokens=True) == text

    padded = tok.encode("Hello", add_bos=True, add_eos=True, max_length=12, pad_to_max_length=True)
    assert len(padded) == 12
    assert padded[-1] == tok.pad_id
    assert tok.decode(padded, skip_special_tokens=True) == "Hello"

