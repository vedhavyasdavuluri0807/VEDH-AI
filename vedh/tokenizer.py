"""Custom byte-level Byte Pair Encoding (BPE) tokenizer built from scratch."""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from vedh.config import TokenizerConfig


# Pre-tokenization pattern: splits contractions, words with optional leading space,
# numbers, punctuation runs, and whitespace runs while preserving exact spacing.
PRETOKEN_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""",
    re.UNICODE,
)


def bytes_to_unicode() -> Tuple[Dict[int, str], Dict[str, int]]:
    """Build a reversible mapping between all 256 byte values and printable Unicode chars.

    This ensures every raw UTF-8 byte maps cleanly to a single printable character
    without colliding with whitespace or control characters during BPE merging.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_encoder = {b: chr(c) for b, c in zip(bs, cs)}
    byte_decoder = {chr(c): b for b, c in zip(bs, cs)}
    return byte_encoder, byte_decoder


def _get_pair_stats(word_freqs: Dict[Tuple[str, ...], int]) -> Counter[Tuple[str, str]]:
    """Count adjacent symbol pairs weighted by pre-token frequency."""
    pairs: Counter[Tuple[str, str]] = Counter()
    for word, freq in word_freqs.items():
        if len(word) < 2:
            continue
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] += freq
    return pairs


def _merge_word(word: Tuple[str, ...], pair: Tuple[str, str], merged: str) -> Tuple[str, ...]:
    """Merge all non-overlapping occurrences of `pair` inside `word`."""
    first, second = pair
    new_word: List[str] = []
    i = 0
    n = len(word)
    while i < n:
        if i < n - 1 and word[i] == first and word[i + 1] == second:
            new_word.append(merged)
            i += 2
        else:
            new_word.append(word[i])
            i += 1
    return tuple(new_word)


class ByteLevelBPETokenizer:
    """Deterministic byte-level BPE tokenizer trained solely on local datasets."""

    def __init__(self, config: Optional[TokenizerConfig] = None) -> None:
        self.config = config or TokenizerConfig()
        self.byte_encoder, self.byte_decoder = bytes_to_unicode()

        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}
        self.trained: bool = False

        self._initialize_base_vocab()

    def _initialize_base_vocab(self) -> None:
        """Initialize special tokens (IDs 0..3) and all 256 byte-level symbols."""
        self.token_to_id = {}
        self.id_to_token = {}

        for token in self.config.special_tokens:
            idx = len(self.token_to_id)
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

        for b in range(256):
            ch = self.byte_encoder[b]
            if ch not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[ch] = idx
                self.id_to_token[idx] = ch

    @property
    def pad_id(self) -> int:
        return self.token_to_id[self.config.pad_token]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[self.config.bos_token]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[self.config.eos_token]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[self.config.unk_token]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def train(
        self,
        texts: Iterable[str],
        vocab_size: Optional[int] = None,
        min_frequency: Optional[int] = None,
        max_documents: Optional[int] = None,
    ) -> Dict[str, int]:
        """Train BPE merge rules deterministically with incremental pair-index updates."""
        target_vocab_size = vocab_size if vocab_size is not None else self.config.vocab_size
        min_freq = min_frequency if min_frequency is not None else self.config.min_frequency

        self._initialize_base_vocab()
        self.merges = []
        self.merge_ranks = {}
        self._bpe_cache.clear()

        if target_vocab_size < len(self.token_to_id):
            raise ValueError(
                f"Target vocab_size ({target_vocab_size}) cannot be smaller than "
                f"base special+byte vocabulary ({len(self.token_to_id)})"
            )

        raw_word_counts: Counter[str] = Counter()
        doc_count = 0
        for text in texts:
            if not text:
                continue
            doc_count += 1
            for match in PRETOKEN_PATTERN.findall(text):
                encoded_bytes = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
                raw_word_counts[encoded_bytes] += 1
            if max_documents is not None and doc_count >= max_documents:
                break

        if doc_count == 0 or not raw_word_counts:
            raise ValueError("Cannot train tokenizer on empty corpus.")

        words: List[Tuple[str, ...]] = []
        freqs: List[int] = []
        for word_str, freq in sorted(raw_word_counts.items()):
            words.append(tuple(word_str))
            freqs.append(freq)

        pair_counts: Counter[Tuple[str, str]] = Counter()
        pair_to_words: Dict[Tuple[str, str], set[int]] = {}
        for wid, (word, freq) in enumerate(zip(words, freqs)):
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_counts[pair] += freq
                if pair not in pair_to_words:
                    pair_to_words[pair] = set()
                pair_to_words[pair].add(wid)

        pair_heap: List[Tuple[int, Tuple[str, str]]] = [
            (-cnt, pair) for pair, cnt in pair_counts.items() if cnt >= min_freq
        ]
        heapq.heapify(pair_heap)

        while len(self.token_to_id) < target_vocab_size and pair_heap:
            best_pair: Optional[Tuple[str, str]] = None
            best_freq = 0
            while pair_heap:
                neg_cnt, cand = heapq.heappop(pair_heap)
                cur_cnt = pair_counts.get(cand, 0)
                if cur_cnt <= 0 or cur_cnt < min_freq:
                    continue
                if cur_cnt == -neg_cnt:
                    best_pair = cand
                    best_freq = cur_cnt
                    break
                # Stale heap entry with changed frequency: re-insert current count
                heapq.heappush(pair_heap, (-cur_cnt, cand))

            if best_pair is None or best_freq < min_freq:
                break

            merged_token = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = len(self.merges) - 1

            if merged_token not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[merged_token] = idx
                self.id_to_token[idx] = merged_token

            affected_wids = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)
            touched_pairs: set[Tuple[str, str]] = set()

            for wid in affected_wids:
                old_word = words[wid]
                freq = freqs[wid]
                for i in range(len(old_word) - 1):
                    old_pair = (old_word[i], old_word[i + 1])
                    if old_pair != best_pair:
                        pair_counts[old_pair] -= freq
                        if pair_counts[old_pair] <= 0:
                            pair_counts.pop(old_pair, None)
                        else:
                            touched_pairs.add(old_pair)
                        wset = pair_to_words.get(old_pair)
                        if wset is not None:
                            wset.discard(wid)

                new_word = _merge_word(old_word, best_pair, merged_token)
                words[wid] = new_word
                for i in range(len(new_word) - 1):
                    new_pair = (new_word[i], new_word[i + 1])
                    pair_counts[new_pair] += freq
                    touched_pairs.add(new_pair)
                    if new_pair not in pair_to_words:
                        pair_to_words[new_pair] = set()
                    pair_to_words[new_pair].add(wid)

            for tp in touched_pairs:
                cnt = pair_counts.get(tp, 0)
                if cnt >= min_freq:
                    heapq.heappush(pair_heap, (-cnt, tp))

        self.config.vocab_size = len(self.token_to_id)
        self.trained = True
        return {
            "documents": doc_count,
            "unique_pretokens": len(raw_word_counts),
            "merges_learned": len(self.merges),
            "vocab_size": len(self.token_to_id),
        }

    def _bpe(self, token: str) -> Tuple[str, ...]:
        """Apply learned BPE merges to a single byte-encoded pre-token."""
        if token in self._bpe_cache:
            return self._bpe_cache[token]

        word: Tuple[str, ...] = tuple(token)
        if len(word) <= 1 or not self.merge_ranks:
            self._bpe_cache[token] = word
            return word

        while len(word) > 1:
            candidate_pairs = [
                (self.merge_ranks[(word[i], word[i + 1])], (word[i], word[i + 1]))
                for i in range(len(word) - 1)
                if (word[i], word[i + 1]) in self.merge_ranks
            ]
            if not candidate_pairs:
                break
            _, best_pair = min(candidate_pairs, key=lambda item: item[0])
            word = _merge_word(word, best_pair, best_pair[0] + best_pair[1])

        self._bpe_cache[token] = word
        return word

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: Optional[int] = None,
        pad_to_max_length: bool = False,
    ) -> List[int]:
        """Encode a string into token IDs."""
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)

        special_set = set(self.config.special_tokens)
        special_pattern = re.compile(
            "(" + "|".join(re.escape(tok) for tok in self.config.special_tokens) + ")"
        )
        segments = special_pattern.split(text)

        for seg in segments:
            if not seg:
                continue
            if seg in special_set:
                ids.append(self.token_to_id[seg])
                continue
            for match in PRETOKEN_PATTERN.findall(seg):
                byte_token = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
                for bpe_piece in self._bpe(byte_token):
                    ids.append(self.token_to_id.get(bpe_piece, self.unk_id))

        if add_eos:
            ids.append(self.eos_id)

        if max_length is not None:
            if len(ids) > max_length:
                ids = ids[:max_length]
                if add_eos and max_length > 0:
                    ids[-1] = self.eos_id
            elif pad_to_max_length and len(ids) < max_length:
                ids.extend([self.pad_id] * (max_length - len(ids)))

        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into UTF-8 text."""
        special_ids = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}
        byte_buffer = bytearray()
        text_parts: List[str] = []

        def flush_bytes() -> None:
            if byte_buffer:
                text_parts.append(byte_buffer.decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for tid in token_ids:
            idx = int(tid)
            if idx in special_ids:
                if skip_special_tokens:
                    continue
                flush_bytes()
                text_parts.append(self.id_to_token.get(idx, self.config.unk_token))
                continue

            token = self.id_to_token.get(idx)
            if token is None:
                if not skip_special_tokens:
                    flush_bytes()
                    text_parts.append(self.config.unk_token)
                continue

            for ch in token:
                b = self.byte_decoder.get(ch)
                if b is not None:
                    byte_buffer.append(b)
                else:
                    flush_bytes()
                    text_parts.append(ch)

        flush_bytes()
        return "".join(text_parts)

    def save(self, path: str | Path) -> None:
        """Serialize vocabulary, merge rules, and config to JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "vedh-bpe-v1",
            "trained": self.trained,
            "config": {
                "vocab_size": self.config.vocab_size,
                "pad_token": self.config.pad_token,
                "bos_token": self.config.bos_token,
                "eos_token": self.config.eos_token,
                "unk_token": self.config.unk_token,
                "min_frequency": self.config.min_frequency,
            },
            "vocab": self.token_to_id,
            "merges": [[a, b] for a, b in self.merges],
        }
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ByteLevelBPETokenizer":
        """Load a serialized tokenizer from disk."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Tokenizer file not found: {in_path}")
        with in_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if payload.get("format") != "vedh-bpe-v1":
            raise ValueError(f"Unsupported tokenizer format: {payload.get('format')}")

        cfg = TokenizerConfig(**payload["config"])
        tok = cls(cfg)
        vocab = payload["vocab"]
        if sorted(vocab.values()) != list(range(len(vocab))):
            raise ValueError("Tokenizer IDs must be unique contiguous integers")
        if any(vocab.get(token) != i for i, token in enumerate(cfg.special_tokens)):
            raise ValueError("Tokenizer special token IDs do not match the format")
        if any(token not in vocab for token in tok.token_to_id):
            raise ValueError("Tokenizer is missing base byte tokens")
        tok.token_to_id = {str(k): int(v) for k, v in payload["vocab"].items()}
        tok.id_to_token = {int(v): str(k) for k, v in tok.token_to_id.items()}
        tok.merges = [(str(a), str(b)) for a, b in payload["merges"]]
        tok.merge_ranks = {pair: idx for idx, pair in enumerate(tok.merges)}
        tok.trained = bool(payload.get("trained", True))
        tok._bpe_cache.clear()
        return tok

