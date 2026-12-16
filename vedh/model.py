"""VEDH decoder-only Transformer model with language and decision heads."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vedh.config import DecisionConfig, ModelConfig
from vedh.transformer import TransformerBlock


class DecisionProjectionHead(nn.Module):
    """Trainable classification head mapping Transformer hidden states to actions."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        num_actions: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(pooled_hidden))


class VEDHModel(nn.Module):
    """Decoder-only Transformer model built from scratch for VEDH-AI."""

    def __init__(
        self,
        config: ModelConfig,
        decision_config: Optional[DecisionConfig] = None,
    ) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.decision_config = decision_config or DecisionConfig()

        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.embed_dim)
        self.emb_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.ln_f = nn.LayerNorm(config.embed_dim)

        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

        self.decision_head = DecisionProjectionHead(
            embed_dim=config.embed_dim,
            hidden_dim=self.decision_config.hidden_dim,
            num_actions=len(self.decision_config.actions),
            dropout=self.decision_config.dropout,
        )

        self.apply(self._init_weights)
        # Scale residual output projections by 1 / sqrt(2 * num_layers)
        residual_std = config.init_std / math.sqrt(2 * config.num_layers)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.init_std
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return exact unique parameter count (respecting tied weights)."""
        seen_ptrs: set[int] = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            ptr = p.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total += p.numel()
        return total

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return parameter counts by major model component."""
        def _count(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters())

        emb = _count(self.token_embedding) + _count(self.position_embedding)
        blocks = _count(self.blocks) + _count(self.ln_f)
        lm = 0 if self.config.tie_weights else _count(self.lm_head)
        decision = _count(self.decision_head)
        return {
            "embeddings": emb,
            "transformer_blocks": blocks,
            "lm_head_untied": lm,
            "decision_head": decision,
            "total_unique": self.count_parameters(trainable_only=False),
            "trainable_unique": self.count_parameters(trainable_only=True),
        }

    def encode_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        gradient_checkpointing: bool = False,
    ) -> torch.Tensor:
        """Run token+position embeddings and all Transformer blocks."""
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(
                f"Input length {seq_len} exceeds context_length {self.config.context_length}"
            )

        positions = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions).unsqueeze(0)
        x = self.emb_dropout(x)

        use_ckpt = bool(gradient_checkpointing and self.training and x.requires_grad)
        for block in self.blocks:
            if use_ckpt:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, attention_mask, use_reentrant=False
                )
            else:
                x = block(x, attention_mask=attention_mask)

        return self.ln_f(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        pad_id: int = 0,
        gradient_checkpointing: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass for language modeling.

        Returns:
            logits: (batch_size, seq_len, vocab_size)
            loss: scalar cross-entropy loss if targets is provided, else None.
        """
        hidden = self.encode_hidden(
            input_ids,
            attention_mask=attention_mask,
            gradient_checkpointing=gradient_checkpointing,
        )
        logits = self.lm_head(hidden)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=pad_id,
            )
        return logits, loss

    def forward_decision(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict action logits using the last valid token representation.

        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len) with 1 for real tokens, 0 for pad.
            action_mask: Optional bool/binary tensor of shape (batch_size, num_actions)
                where 1/True indicates valid actions and 0/False masks invalid actions.
        """
        hidden = self.encode_hidden(input_ids, attention_mask=attention_mask)
        if attention_mask is not None:
            lengths = attention_mask.long().sum(dim=1).clamp(min=1) - 1
            batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
            pooled = hidden[batch_indices, lengths]
        else:
            pooled = hidden[:, -1, :]

        action_logits = self.decision_head(pooled)
        if action_mask is not None:
            valid = action_mask.to(dtype=torch.bool)
            action_logits = action_logits.masked_fill(~valid, float("-inf"))
        return action_logits

