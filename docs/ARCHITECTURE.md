# VEDH-AI Architecture

## Overview

VEDH-AI (`VEDH-10M`, v0.1.0) is a decoder-only Transformer implemented from scratch in PyTorch. All weights are initialized randomly (`N(0, 0.02)` with residual projection scaling `0.02 / sqrt(2 * num_layers)`), and tokenization uses a custom byte-level BPE tokenizer trained solely on local datasets.

```text
Input Text
   │
   ▼
[Byte-Level BPE Tokenizer]  ──► Token IDs (PAD=0, BOS=1, EOS=2, UNK=3, 256 bytes + merges)
   │
   ▼
[Token Embedding (V x D)] + [Learned Positional Embedding (L x D)] + Dropout
   │
   ▼
┌────────────────────────────────────────────────────────┐
│ Transformer Block x N (Pre-LN Decoder)                 │
│   x = x + CausalMultiHeadSelfAttention(LayerNorm(x))   │
│   x = x + FeedForward_GELU(LayerNorm(x))               │
└────────────────────────────────────────────────────────┘
   │
   ▼
[Final LayerNorm]
   ├──► [Language Head: Linear(D -> V, weight-tied)] ──► Next-Token Logits
   └──► [Decision Head: LayerNorm -> MLP -> 7 Actions] ──► Action Masking + Softmax
```

## Components

1. **Custom Tokenizer (`vedh/tokenizer.py`)**
   - Reversible 256-byte to printable Unicode mapping (`bytes_to_unicode`).
   - Deterministic frequency + lexicographical tie-breaking BPE merge learner.
   - Fixed special tokens (`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|unk|>`).

2. **Causal Multi-Head Self-Attention (`vedh/attention.py`)**
   - Combined QKV projection split across `num_heads` heads (`head_dim = embed_dim // num_heads`).
   - Lower-triangular causal buffer preventing any token from attending to future positions.
   - Optional padding mask (`attention_mask`) with all-masked row protection against `NaN` in softmax.

3. **Transformer Blocks (`vedh/transformer.py`)**
   - Pre-LayerNorm (`ln1`, `ln2`) residual connections.
   - Two-layer position-wise FFN with `GELU` activation and dropout.

4. **Language & Decision Heads (`vedh/model.py`, `vedh/decision.py`)**
   - Language head shares weights with `token_embedding.weight` (`tie_weights=true`).
   - Decision head pools the hidden state of the last valid (non-pad) token and predicts logits over `OBSERVE`, `ANALYZE`, `PLAN`, `RESPOND`, `ASK`, `WAIT`, and `STOP`.
   - Invalid actions are masked to `-inf` prior to softmax normalization.

5. **Controlled Environment & Episodic Memory (`vedh/environment.py`, `vedh/memory.py`)**
   - `SimulatedEnvironment` enforces in-memory state transitions with no OS, shell, network, or file-modification privileges.
   - `EpisodicMemory` persists observations, actions, confidences, outcomes, and rewards to SQLite without altering neural weights.

