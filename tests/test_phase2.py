"""Phase 2 automated tests: dataset preparation, tokenizer eval, interruption/recovery,
metric exports, dashboard, frozen backbone stability, and decision isolation."""

import csv
import json
from pathlib import Path

import torch

from training.dashboard import load_and_render_dashboard
from training.evaluate_tokenizer import benchmark_tokenizer_vocab_sizes, evaluate_tokenizer
from training.prepare_dataset import (
    PreparationConfig,
    normalize_text,
    prepare_dataset,
    verify_prepared_dataset,
)
from training.train_decision import compare_decision_strategies, train_decision_head
from training.train_language import load_checkpoint, train_language_model
from training.train_tokenizer import train_tokenizer_from_config
from vedh.config import TokenizerConfig, VEDHConfig
from vedh.environment import HELD_OUT_SCENARIOS, TRAIN_SCENARIOS, check_scenario_isolation
from vedh.tokenizer import ByteLevelBPETokenizer


def test_dataset_cleaning_dedup_and_split_isolation(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Mix of .txt, .md, .csv, .jsonl with empty lines, control chars, exact/near dups, and Unicode
    (raw_dir / "sample.txt").write_text(
        "\n\n"
        "First unique English document about neural networks.\x00\n\n"
        "First unique English document about neural networks.\n\n"  # exact dup
        "tiny\n\n"  # quality-filtered (< min_chars/words)
        "Second document covers Unicode café naïve नमस्ते αβγ.\n\n",
        encoding="utf-8",
    )
    (raw_dir / "notes.md").write_text(
        "---\ntitle: Demo\n---\n\n# Architecture\n\nThird unique markdown document explaining causal masks.\n\n"
        "Fourth unique markdown document covering AdamW optimization.\n",
        encoding="utf-8",
    )
    (raw_dir / "rows.csv").write_text(
        "id,language,license,text\n"
        '1,en,Apache-2.0,"Fifth unique document stored in CSV format with provenance."\n'
        '2,en,Apache-2.0,"Sixth unique document stored in CSV format for validation split."\n'
        '3,en,Apache-2.0,"Sixth unique document stored in CSV format for validation split!"\n',  # near dup
        encoding="utf-8",
    )
    (raw_dir / "more.jsonl").write_text(
        json.dumps({"id": "j1", "text": "Seventh unique JSONL document about SQLite episodic memory."}) + "\n"
        + json.dumps({"id": "j2", "text": "Eighth unique JSONL document about token budgets and early stopping."}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "processed"
    prep_cfg = PreparationConfig(
        train_split=0.7,
        val_split=0.15,
        test_split=0.15,
        min_chars=20,
        min_words=4,
    )
    report = prepare_dataset(raw_dir, out_dir, prep_config=prep_cfg)
    assert report.exact_duplicates_removed >= 1
    assert report.near_duplicates_removed >= 1
    assert report.quality_filtered >= 1
    assert report.retained_documents == (
        report.train_documents + report.val_documents + report.test_documents
    )

    verification = verify_prepared_dataset(report.manifest_path)
    assert verification["verified"] is True
    assert verification["overlap"] == 0

    norm_check = normalize_text("Hello\r\n\r\n\r\nWorld   test\x07")
    assert norm_check == "Hello\n\nWorld test"


def test_tokenizer_evaluation_and_vocab_benchmark(tmp_path: Path) -> None:
    docs = [
        "VEDH-7.5M trains custom byte-level BPE tokenizers from scratch on local corpora.",
        "Subword compression reduces token counts while preserving exact Unicode round-trips.",
        "Validation documents stay strictly isolated from tokenizer merge learning.",
        "Multilingual readiness supports accented Latin café, Devanagari नमस्ते, and Greek αβγ.",
        "Throughput benchmarks measure tokens per second across batch sizes and contexts.",
        "Checkpoints record optimizer state, learning rate schedule, and validation perplexity.",
    ]
    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_text("\n".join(docs), encoding="utf-8")

    tok = ByteLevelBPETokenizer(TokenizerConfig(vocab_size=340, min_frequency=1))
    tok.train(docs[:4])
    metrics = evaluate_tokenizer(tok, docs[4:])
    assert 0.0 < metrics.vocab_utilization <= 1.0
    assert metrics.avg_tokens_per_word > 0.0
    assert metrics.compression_ratio_bytes_per_token > 0.0
    assert metrics.unicode_round_trip_accuracy == 1.0
    assert metrics.unk_token_frequency == 0.0
    assert metrics.encode_tokens_per_sec > 0.0

    bench = benchmark_tokenizer_vocab_sizes(
        dataset_path=corpus_file,
        vocab_sizes=(300, 350),
        min_frequency=1,
        val_split=0.3,
        seed=42,
    )
    assert len(bench["results"]) == 2
    assert bench["recommended_target_vocab_size"] in {300, 350}


def test_training_interruption_recovery_exports_and_dashboard(tmp_path: Path) -> None:
    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_text(
        "\n".join(
            [
                "VEDH-7.5M supports graceful interruption and checkpoint recovery.",
                "Metrics export writes CSV and JSON files during language training.",
                "Best validation checkpoints are saved independently of latest checkpoints.",
                "Token budgets and duration limits stop runs cleanly when reached.",
                "Early stopping tracks validation loss improvements over evaluation steps.",
                "Perplexity reflects exponential cross-entropy on held-out validation splits.",
                "Local hardware benchmarks inspect CUDA memory allocation and throughput.",
                "Terminal dashboards display real measured progress without mocked values.",
            ]
        ),
        encoding="utf-8",
    )

    cfg = VEDHConfig.from_json("configs/smoke_test.json")
    cfg.training.checkpoint_dir = str(tmp_path / "ckpts")
    cfg.training.log_dir = str(tmp_path / "logs")
    cfg.training.log_interval = 2
    cfg.training.eval_interval = 4

    tok_path = tmp_path / "ckpts" / "tokenizer.json"
    train_tokenizer_from_config(cfg, corpus_file, output_path=tok_path)

    ckpt_path = tmp_path / "ckpts" / "lang.pt"
    interrupted_res = train_language_model(
        config=cfg,
        dataset_path=corpus_file,
        tokenizer_path=tok_path,
        max_steps_override=12,
        output_checkpoint=ckpt_path,
        interrupt_after_step=5,
    )
    assert interrupted_res.interrupted is True
    assert interrupted_res.stopped_reason == "interrupted"
    assert interrupted_res.steps_completed == 5
    assert Path(interrupted_res.metrics_json_path).exists()
    assert Path(interrupted_res.metrics_csv_path).exists()

    with Path(interrupted_res.metrics_csv_path).open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 2
    assert "val_perplexity" in rows[0]

    rendered = load_and_render_dashboard(interrupted_res.metrics_json_path)
    assert "VEDH-AI Training Dashboard" in rendered
    assert "5/12" in rendered

    resumed_res = train_language_model(
        config=cfg,
        dataset_path=corpus_file,
        tokenizer_path=tok_path,
        resume_from=ckpt_path,
        max_steps_override=10,
        output_checkpoint=ckpt_path,
    )
    assert resumed_res.interrupted is False
    assert resumed_res.steps_completed == 10
    assert resumed_res.tokens_processed > interrupted_res.tokens_processed


def test_frozen_backbone_and_decision_isolation(tmp_path: Path) -> None:
    isolation = check_scenario_isolation(TRAIN_SCENARIOS, HELD_OUT_SCENARIOS)
    assert isolation["isolated"] is True
    assert isolation["train_scenarios"] >= 10
    assert isolation["eval_scenarios"] >= 5

    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_text(
        "\n".join(
            [
                "Frozen backbones preserve language modeling representations completely.",
                "Decision heads classify observe, analyze, plan, respond, ask, wait, and stop.",
                "Reduced backbone learning rates limit forgetting during joint fine-tuning.",
                "Held-out scenarios verify generalization beyond memorized training wording.",
                "Simulated environments enforce valid action masks and step budgets.",
                "Validation perplexity measures whether language predictions degraded.",
            ]
        ),
        encoding="utf-8",
    )

    cfg = VEDHConfig.from_json("configs/smoke_test.json")
    cfg.training.checkpoint_dir = str(tmp_path / "ckpts")
    cfg.training.log_dir = str(tmp_path / "logs")

    tok_path = tmp_path / "ckpts" / "tokenizer.json"
    train_tokenizer_from_config(cfg, corpus_file, output_path=tok_path)

    lang_ckpt = tmp_path / "ckpts" / "lang.pt"
    train_language_model(
        config=cfg,
        dataset_path=corpus_file,
        tokenizer_path=tok_path,
        max_steps_override=10,
        output_checkpoint=lang_ckpt,
    )

    base_model, _, _ = load_checkpoint(lang_ckpt, device="cpu")
    base_state = {k: v.clone() for k, v in base_model.state_dict().items()}

    frozen_ckpt = tmp_path / "ckpts" / "dec_frozen.pt"
    dec_res = train_decision_head(
        config=cfg,
        tokenizer_path=tok_path,
        checkpoint_in=lang_ckpt,
        output_checkpoint=frozen_ckpt,
        epochs_override=10,
        backbone_mode_override="frozen",
    )
    assert dec_res.backbone_mode == "frozen"

    frozen_model, _, _ = load_checkpoint(frozen_ckpt, device="cpu")
    for name, tensor in frozen_model.state_dict().items():
        if not name.startswith("decision_head."):
            assert torch.equal(tensor, base_state[name]), f"Backbone weight {name} changed when frozen!"

    comp = compare_decision_strategies(
        config=cfg,
        tokenizer_path=tok_path,
        language_checkpoint=lang_ckpt,
        language_dataset_path=corpus_file,
        epochs_override=10,
        output_dir=tmp_path / "ckpts",
    )
    assert len(comp["strategies"]) == 3
    frozen_entry = next(s for s in comp["strategies"] if s["backbone_mode"] == "frozen")
    assert frozen_entry["language_val_loss_delta"] == 0.0

