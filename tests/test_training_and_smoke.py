"""End-to-end smoke test and dataset/checkpoint verification for VEDH-AI Phase 1."""

from pathlib import Path

import torch

from training.dataset import build_language_datasets
from training.evaluate import evaluate_all, run_simulated_episodes
from training.train_decision import train_decision_head
from training.train_language import load_checkpoint, train_language_model
from training.train_tokenizer import train_tokenizer_from_config
from vedh.config import VEDHConfig
from vedh.environment import HELD_OUT_SCENARIOS
from vedh.generation import generate_text
from vedh.memory import EpisodicMemory
from vedh.tokenizer import ByteLevelBPETokenizer


def test_document_split_prevents_leakage(tmp_path: Path) -> None:
    corpus = tmp_path / "docs.txt"
    docs = [f"UniqueDocumentMarker_{i} demonstrates split isolation." for i in range(10)]
    corpus.write_text("\n".join(docs), encoding="utf-8")

    tok = ByteLevelBPETokenizer()
    tok.train(docs, vocab_size=320, min_frequency=1)

    train_ds, val_ds, stats = build_language_datasets(
        dataset_path=corpus,
        tokenizer=tok,
        context_length=32,
        val_split=0.2,
        seed=42,
    )
    assert stats["train_documents"] == 8
    assert stats["val_documents"] == 2
    assert len(train_ds) >= 1 and len(val_ds) >= 1


def test_end_to_end_smoke_pipeline(tmp_path: Path) -> None:
    # 1. Create a small original training dataset
    dataset_file = tmp_path / "smoke_corpus.txt"
    dataset_file.write_text(
        "\n".join(
            [
                "VEDH-AI initializes all neural weights randomly without pretrained models.",
                "Causal self-attention restricts each token to past and current positions.",
                "Byte-level BPE learns merges deterministically from local text corpora.",
                "Layer normalization and residual connections stabilize deep decoder training.",
                "Cross-entropy loss guides next-token prediction over context sequences.",
                "The decision head predicts observe, analyze, plan, respond, ask, wait, or stop.",
                "Simulated tasks evaluate action selection in held-out environments.",
                "SQLite episodic memory records observations, actions, outcomes, and rewards.",
            ]
        ),
        encoding="utf-8",
    )

    cfg = VEDHConfig.from_json("configs/smoke_test.json")
    cfg.training.checkpoint_dir = str(tmp_path / "checkpoints")
    cfg.training.log_dir = str(tmp_path / "logs")
    cfg.memory.db_path = str(tmp_path / "logs" / "memory.sqlite")

    # 2. Train custom tokenizer
    tok_path = tmp_path / "checkpoints" / "tokenizer.json"
    tok_summary = train_tokenizer_from_config(cfg, dataset_file, output_path=tok_path)
    assert tok_summary["vocab_size"] <= cfg.model.vocab_size
    assert tok_path.exists()

    # 3-6. Initialize model, train language steps, verify finite loss & save checkpoint
    lang_ckpt = tmp_path / "checkpoints" / "lang_smoke.pt"
    lang_res = train_language_model(
        config=cfg,
        dataset_path=dataset_file,
        tokenizer_path=tok_path,
        max_steps_override=15,
        output_checkpoint=lang_ckpt,
    )
    assert lang_res.steps_completed == 15
    assert lang_res.parameter_count > 0
    assert lang_res.final_train_loss > 0.0
    assert lang_res.final_val_loss > 0.0
    assert lang_ckpt.exists()

    # Verify checkpoint resuming advances step count cleanly
    resumed_res = train_language_model(
        config=cfg,
        dataset_path=dataset_file,
        tokenizer_path=tok_path,
        resume_from=lang_ckpt,
        max_steps_override=20,
        output_checkpoint=lang_ckpt,
    )
    assert resumed_res.steps_completed == 20

    # 7-8. Reload checkpoint and generate sample text
    tokenizer = ByteLevelBPETokenizer.load(tok_path)
    reloaded_model, loaded_cfg, payload = load_checkpoint(lang_ckpt, device="cpu")
    assert payload["language_trained"] is True
    gen = generate_text(
        model=reloaded_model,
        tokenizer=tokenizer,
        prompt="VEDH-AI",
        max_new_tokens=12,
        temperature=0.8,
        top_k=20,
        top_p=0.9,
        device="cpu",
    )
    assert gen.full_text.startswith("VEDH-AI")

    # 9-10. Train decision head and evaluate held-out decisions
    dec_ckpt = tmp_path / "checkpoints" / "decision_smoke.pt"
    dec_res = train_decision_head(
        config=loaded_cfg,
        tokenizer_path=tok_path,
        checkpoint_in=lang_ckpt,
        output_checkpoint=dec_ckpt,
        epochs_override=35,
    )
    assert dec_res.train_accuracy >= 0.7
    assert dec_res.held_out_accuracy >= 0.5
    assert dec_ckpt.exists()

    # 11-12. Execute simulated decision episode and verify persistent SQLite memory
    mem = EpisodicMemory(db_path=cfg.memory.db_path, max_records=cfg.memory.max_records)
    dec_model, _, _ = load_checkpoint(dec_ckpt, device="cpu")
    sim = run_simulated_episodes(
        model=dec_model,
        tokenizer=tokenizer,
        config=loaded_cfg,
        held_out=True,
        memory=mem,
        device="cpu",
    )
    assert sim.episodes_run == len(HELD_OUT_SCENARIOS)
    counts = mem.count_records()
    assert counts["episodes"] == len(HELD_OUT_SCENARIOS)
    assert counts["transitions"] >= len(HELD_OUT_SCENARIOS)

    # Also verify full evaluation report
    eval_report = evaluate_all(
        config=loaded_cfg,
        checkpoint_path=dec_ckpt,
        tokenizer_path=tok_path,
        dataset_path=dataset_file,
    )
    assert "language" in eval_report
    assert "decision_held_out" in eval_report
    assert "simulation_held_out" in eval_report

