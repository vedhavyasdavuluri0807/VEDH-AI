"""Autoregressive text generation with temperature, top-k, and top-p sampling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F

from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer


@dataclass
class GenerationResult:
    """Output container for autoregressive text generation."""

    prompt: str
    generated_text: str
    full_text: str
    generated_token_ids: List[int]
    stopped_on_eos: bool


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Sample a single token index from 1D or 2D (batch, vocab) logits."""
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)

    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits / temperature

    if top_k > 0 and top_k < scaled.size(-1):
        top_vals, _ = torch.topk(scaled, top_k, dim=-1)
        cutoff = top_vals[:, -1].unsqueeze(-1)
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Remove tokens with cumulative probability above threshold while keeping first token
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = False

        indices_to_remove = torch.zeros_like(scaled, dtype=torch.bool)
        indices_to_remove.scatter_(1, sorted_indices, sorted_indices_to_remove)
        scaled = scaled.masked_fill(indices_to_remove, float("-inf"))

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_text(
    model: VEDHModel,
    tokenizer: ByteLevelBPETokenizer,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    device: Optional[str | torch.device] = None,
) -> GenerationResult:
    """Autoregressively generate text from `prompt` until max_new_tokens or EOS."""
    was_training = model.training
    model.eval()
    target_device = torch.device(device) if device is not None else next(model.parameters()).device

    prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_id]

    context_len = model.config.context_length
    if len(prompt_ids) > context_len:
        prompt_ids = prompt_ids[-context_len:]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)
    generated_ids: List[int] = []
    stopped_on_eos = False

    for _ in range(max_new_tokens):
        window = input_ids[:, -context_len:]
        logits, _ = model(window)
        next_logits = logits[:, -1, :]
        next_token = sample_next_token(
            next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        next_id = int(next_token.item())
        if next_id == tokenizer.eos_id:
            stopped_on_eos = True
            break
        generated_ids.append(next_id)
        input_ids = torch.cat([input_ids, next_token], dim=1)

    if was_training:
        model.train()

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    full_text = prompt + generated_text
    return GenerationResult(
        prompt=prompt,
        generated_text=generated_text,
        full_text=full_text,
        generated_token_ids=generated_ids,
        stopped_on_eos=stopped_on_eos,
    )

