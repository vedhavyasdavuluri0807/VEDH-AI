"""Tests for zero-dependency Safetensors weight export and parity fixture generation."""

import json
import struct
from pathlib import Path

from training.export_safetensors import (
    export_checkpoint_to_safetensors,
    generate_parity_fixture,
)
from training.train_language import train_language_model
from training.train_tokenizer import train_tokenizer_from_config
from vedh.config import VEDHConfig


def test_export_safetensors_and_parity_fixture(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "\n".join(
            [
                "VEDH-7.5M exports weights to Safetensors for offline Rust inference.",
                "Memory-mapped weight loading avoids duplicate Python checkpoint copies.",
                "Symmetric INT8 quantization preserves prediction quality cleanly.",
                "Causal attention KV caching eliminates redundant prefix recomputation.",
            ]
        ),
        encoding="utf-8",
    )

    cfg = VEDHConfig.from_json("configs/smoke_test.json")
    cfg.training.checkpoint_dir = str(tmp_path / "ckpts")
    cfg.training.log_dir = str(tmp_path / "logs")

    tok_path = tmp_path / "ckpts" / "tok.json"
    train_tokenizer_from_config(cfg, corpus, output_path=tok_path)

    ckpt_path = tmp_path / "ckpts" / "smoke.pt"
    train_language_model(
        config=cfg,
        dataset_path=corpus,
        tokenizer_path=tok_path,
        max_steps_override=4,
        output_checkpoint=ckpt_path,
    )

    export_dir = tmp_path / "st_export"
    res = export_checkpoint_to_safetensors(ckpt_path, export_dir, dtype="f32")
    st_path = Path(res["safetensors_path"])
    assert st_path.exists()
    assert (export_dir / "config.json").exists()
    assert "lm_head.weight" not in res["tensor_names"]
    assert all(not n.endswith(".causal_mask") for n in res["tensor_names"])

    # Validate Safetensors binary header framing
    raw = st_path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    assert header["__metadata__"]["format"] == "vedh-safetensors-v1"
    assert "token_embedding.weight" in header

    fixture_path = tmp_path / "parity.json"
    generate_parity_fixture(ckpt_path, tok_path, fixture_path)
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert len(fixture["forward_parity"]["last_token_logits"]) == cfg.model.vocab_size
    assert len(fixture["decision_parity"]["unmasked_logits"]) == len(cfg.decision.actions)
