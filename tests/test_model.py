"""Tests for VEDH-AI Transformer architecture, causal attention, generation, CPU/CUDA."""

import torch

from vedh.config import DecisionConfig, ModelConfig
from vedh.generation import generate_text
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer
from vedh.config import TokenizerConfig


def _small_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=300,
        embed_dim=32,
        num_layers=2,
        num_heads=4,
        context_length=32,
        ffn_dim=64,
        dropout=0.0,
        tie_weights=True,
    )


def test_model_tensor_dimensions_forward_and_backward() -> None:
    cfg = _small_config()
    model = VEDHModel(cfg, DecisionConfig())
    assert model.lm_head.weight.data_ptr() == model.token_embedding.weight.data_ptr()
    assert model.count_parameters(trainable_only=True) > 0

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.vocab_size, (2, 16))
    attn_mask = torch.ones((2, 16), dtype=torch.long)

    logits, loss = model(input_ids, attention_mask=attn_mask, targets=targets, pad_id=0)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None
    assert torch.isfinite(loss)

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_causal_attention_blocks_future_tokens() -> None:
    torch.manual_seed(0)
    cfg = _small_config()
    model = VEDHModel(cfg, DecisionConfig())
    model.eval()

    seq_a = torch.tensor([[10, 20, 30, 40, 50, 60]], dtype=torch.long)
    seq_b = torch.tensor([[10, 20, 30, 99, 120, 150]], dtype=torch.long)

    with torch.no_grad():
        logits_a, _ = model(seq_a)
        logits_b, _ = model(seq_b)

    # Prefix positions 0..2 must be identical because future tokens 3..5 are causally masked
    assert torch.allclose(logits_a[:, :3, :], logits_b[:, :3, :], atol=1e-6)
    # Position 3 differs because token 3 itself changed
    assert not torch.allclose(logits_a[:, 3, :], logits_b[:, 3, :], atol=1e-5)


def test_text_generation_cpu_and_cuda_if_available() -> None:
    tok = ByteLevelBPETokenizer(TokenizerConfig(vocab_size=300, min_frequency=1))
    tok.train(["VEDH-AI offline transformer test generation."])
    cfg = _small_config()
    cfg.vocab_size = tok.vocab_size

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")

    for dev in devices:
        model = VEDHModel(cfg, DecisionConfig()).to(dev)
        res = generate_text(
            model=model,
            tokenizer=tok,
            prompt="VEDH-AI",
            max_new_tokens=10,
            temperature=0.8,
            top_k=20,
            top_p=0.9,
            device=dev,
        )
        assert res.full_text.startswith("VEDH-AI")
        assert len(res.generated_token_ids) <= 10

