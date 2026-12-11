---
title: VEDH-AI Demonstration Corpus Notes
license: Apache-2.0
dataset_tier: demonstration
---

# Neural Architecture Foundations

VEDH-7.5M implements an eight-layer decoder-only Transformer with two hundred fifty-six embedding dimensions and eight attention heads.

Each decoder block applies layer normalization prior to causal self-attention and position-wise feed-forward projections.

# Local Tokenization Design

Byte-level Byte Pair Encoding converts UTF-8 sequences into reversible byte symbols so Unicode text encodes without unknown-token fallback.

Training the tokenizer strictly on the training partition prevents subword statistics from leaking validation or test documents.

# Safe Offline Engineering

Local training pipelines log wall-clock throughput, GPU memory allocation, validation loss, and perplexity to reproducible JSON and CSV files.

