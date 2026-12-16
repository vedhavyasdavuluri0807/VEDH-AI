"""Zero-dependency Safetensors weight exporter and Python/Rust parity fixture generator."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from training.train_language import load_checkpoint
from vedh.decision import DecisionInput, format_decision_input
from vedh.generation import generate_text
from vedh.tokenizer import ByteLevelBPETokenizer


_DTYPE_MAP = {
    torch.float32: ("F32", np.float32),
    torch.float16: ("F16", np.float16),
    torch.int64: ("I64", np.int64),
    torch.int32: ("I32", np.int32),
    torch.int8: ("I8", np.int8),
    torch.uint8: ("U8", np.uint8),
}


def export_checkpoint_to_safetensors(
    checkpoint_path: str | Path,
    output_dir: str | Path,
    dtype: str = "f32",
) -> Dict[str, Any]:
    """Export a VEDH PyTorch .pt checkpoint to model.safetensors + config.json without external deps."""
    model, cfg, payload = load_checkpoint(checkpoint_path, device="cpu")
    model.eval()

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    safetensors_path = out_root / "model.safetensors"
    config_path = out_root / "config.json"

    target_torch_dtype = torch.float16 if dtype.lower() == "f16" else torch.float32
    st_dtype_str, np_dtype = _DTYPE_MAP[target_torch_dtype]

    sd = model.state_dict()
    header: Dict[str, Any] = {}
    chunks: List[bytes] = []
    offset = 0
    exported_names: List[str] = []

    for name, tensor in sd.items():
        # Skip deterministic causal_mask buffers (reconstructed by Rust)
        if name.endswith(".attn.causal_mask"):
            continue
        # Skip tied lm_head.weight when tie_weights is enabled to satisfy Safetensors non-aliasing
        if cfg.model.tie_weights and name == "lm_head.weight":
            continue

        arr = tensor.detach().cpu().to(dtype=target_torch_dtype).contiguous().numpy().astype(np_dtype)
        raw = arr.tobytes(order="C")
        end_offset = offset + len(raw)
        header[name] = {
            "dtype": st_dtype_str,
            "shape": list(arr.shape),
            "data_offsets": [offset, end_offset],
        }
        chunks.append(raw)
        offset = end_offset
        exported_names.append(name)

    header["__metadata__"] = {
        "format": "vedh-safetensors-v1",
        "model_name": str(cfg.model_name),
        "version": str(cfg.version),
        "tie_weights": "true" if cfg.model.tie_weights else "false",
        "vocab_size": str(cfg.model.vocab_size),
        "language_trained": "true" if payload.get("language_trained", False) else "false",
        "decision_trained": "true" if payload.get("decision_trained", False) else "false",
        "language_steps": str(int(payload.get("language_steps", payload.get("step", 0)))),
        "tokens_processed": str(int(payload.get("tokens_processed", 0))),
    }

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    # Pad header to 8-byte alignment for clean mmap alignment
    pad_len = (8 - (len(header_bytes) % 8)) % 8
    header_bytes_padded = header_bytes + (b" " * pad_len)

    with safetensors_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes_padded)))
        f.write(header_bytes_padded)
        for chunk in chunks:
            f.write(chunk)

    cfg.to_json(config_path)

    return {
        "source_checkpoint": str(checkpoint_path),
        "safetensors_path": str(safetensors_path),
        "config_path": str(config_path),
        "dtype": st_dtype_str,
        "tensors_exported": len(exported_names),
        "tensor_names": exported_names,
        "safetensors_bytes": safetensors_path.stat().st_size,
        "parameter_count": model.count_parameters(trainable_only=True),
    }


@torch.no_grad()
def generate_parity_fixture(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    output_path: str | Path,
) -> Dict[str, Any]:
    """Generate deterministic Python PyTorch reference outputs for Rust parity testing."""
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    model, cfg, _ = load_checkpoint(checkpoint_path, device="cpu")
    model.eval()

    tokenizer_cases = [
        "The sun is",
        "VEDH-7.5M offline_rust_test",
        "café naïve नमस्ते αβγ 🚀",
        "Line1\nLine2\tTabbed_underscore",
    ]
    tok_results = []
    for text in tokenizer_cases:
        ids = tokenizer.encode(text, add_bos=True, add_eos=False)
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        tok_results.append({"text": text, "ids_bos": ids, "decoded": decoded})

    prompt = "The sun is"
    prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)[-cfg.model.context_length :]
    inp = torch.tensor([prompt_ids], dtype=torch.long)
    logits, _ = model(inp)
    last_logits = logits[0, -1, :].cpu().numpy().astype(np.float32).tolist()

    # Second prompt for multi-token greedy parity
    greedy_res = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt,
        max_new_tokens=16,
        temperature=0.0,
        device="cpu",
    )

    # Decision parity
    din = DecisionInput(
        goal="Diagnose power rail ripple and report mitigation.",
        observation="Raw voltage trace shows 180mV droop during burst.",
        context="domain=power_rail",
        available_actions=["OBSERVE", "ANALYZE", "WAIT", "STOP"],
        step=0,
        max_steps=10,
    )
    dec_prompt = format_decision_input(din)
    dec_ids = tokenizer.encode(dec_prompt, add_bos=True, add_eos=False)[-cfg.model.context_length :]
    dec_inp = torch.tensor([dec_ids], dtype=torch.long)
    dec_attn = torch.ones_like(dec_inp, dtype=torch.long)
    dec_logits_unmasked = model.forward_decision(dec_inp, attention_mask=dec_attn).squeeze(0).cpu().numpy().tolist()

    fixture = {
        "checkpoint": str(checkpoint_path),
        "tokenizer": str(tokenizer_path),
        "model_name": cfg.model_name,
        "vocab_size": cfg.model.vocab_size,
        "tokenizer_cases": tok_results,
        "forward_parity": {
            "prompt": prompt,
            "input_ids": prompt_ids,
            "last_token_logits": last_logits,
            "greedy_16_tokens": greedy_res.generated_token_ids,
            "greedy_16_text": greedy_res.generated_text,
        },
        "decision_parity": {
            "prompt_text": dec_prompt,
            "input_ids": dec_ids,
            "unmasked_logits": dec_logits_unmasked,
        },
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fixture, indent=2), encoding="utf-8")
    return {"fixture_path": str(out), "prompt_tokens": len(prompt_ids)}
