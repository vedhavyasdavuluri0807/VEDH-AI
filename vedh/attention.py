"""Causal multi-head self-attention implemented from scratch in PyTorch."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from vedh.config import ModelConfig


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional padding mask."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.embed_dim % config.num_heads != 0:
            raise ValueError(
                f"embed_dim ({config.embed_dim}) must be divisible by num_heads ({config.num_heads})"
            )

        self.embed_dim = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        self.context_length = config.context_length
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.qkv_proj = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=config.bias)
        self.out_proj = nn.Linear(config.embed_dim, config.embed_dim, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        causal_mask = torch.tril(torch.ones(config.context_length, config.context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", causal_mask.view(1, 1, config.context_length, config.context_length))

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute masked multi-head causal self-attention.

        Args:
            x: Tensor of shape (batch_size, seq_len, embed_dim).
            attention_mask: Optional binary mask of shape (batch_size, seq_len)
                where 1 indicates a valid token and 0 indicates padding.

        Returns:
            Tensor of shape (batch_size, seq_len, embed_dim).
        """
        batch_size, seq_len, embed_dim = x.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"Sequence length {seq_len} exceeds configured context_length {self.context_length}"
            )

        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        causal = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(~causal, float("-inf"))

        if attention_mask is not None:
            key_mask = attention_mask[:, None, None, :].to(dtype=torch.bool)
            # Only mask padding keys so padded positions do not leak into valid tokens;
            # keep diagonal safe if an entire prefix row happens to be padded.
            scores = scores.masked_fill(~key_mask, float("-inf"))
            # Guard against all-masked rows producing NaN in softmax
            all_masked = ~causal | ~key_mask
            fully_masked_rows = all_masked.all(dim=-1, keepdim=True)
            if fully_masked_rows.any():
                scores = scores.masked_fill(fully_masked_rows, 0.0)

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        return self.resid_dropout(self.out_proj(context))

