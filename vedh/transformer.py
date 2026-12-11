"""Transformer feed-forward network and decoder block."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from vedh.attention import CausalSelfAttention
from vedh.config import ModelConfig


def _build_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "gelu":
        return nn.GELU()
    if key == "relu":
        return nn.ReLU()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation function: {name}")


class FeedForward(nn.Module):
    """Position-wise two-layer feed-forward network with GELU activation."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.embed_dim, config.ffn_dim, bias=config.bias)
        self.activation = _build_activation(config.activation)
        self.act_dropout = nn.Dropout(config.dropout)
        self.fc2 = nn.Linear(config.ffn_dim, config.embed_dim, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.activation(x)
        x = self.act_dropout(x)
        x = self.fc2(x)
        return self.resid_dropout(x)


class TransformerBlock(nn.Module):
    """Pre-LN decoder-only Transformer block with residual connections."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.embed_dim)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.embed_dim)
        self.ffn = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attention_mask=attention_mask)
        x = x + self.ffn(self.ln2(x))
        return x

