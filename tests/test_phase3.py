"""Phase 3 automated tests: dataset registry, streaming prep, binary memmap tokens,
tokenizer compatibility, token budgets, state recovery, language eval, and expanded decisions."""

import bz2
import json
from pathlib import Path

import pytest
import torch

from training.binary_dataset import (
    MemoryMappedTokenDataset,
    write_binary_splits_from_manifest,
)
from training.dashboard import load_and_render_dashboard
from training.dataset import build_language_datasets
from training.dataset_manager import DatasetManager
from training.language_eval import evaluate_checkpoint_language_suite
from training.prepare_dataset import (
    PreparationConfig,
    benchmark_preprocessing_pipeline,
    prepare_dataset,
    verify_prepared_dataset,
)
from training.train_language import train_language_model
from training.train_tokenizer import (
    train_tokenizer_from_config,
    verify_tokenizer_checkpoint_compatibility,
)
from vedh.config import TokenizerConfig, VEDHConfig
from vedh.environment import HELD_OUT_SCENARIOS, TRAIN_SCENARIOS, check_scenario_isolation
from vedh.tokenizer import ByteLevelBPETokenizer


def test_dataset_registry_gating_and_offline_import(tmp_path: Path) -> None:
    mgr = DatasetManager(
        registry_path="configs/dataset_sources.json",
        cache_dir=tmp_path / "cache",
    )
    plan = mgr.plan_acquisition(["simple_wikipedia", "original_conversations"])
    assert plan["total_expected_download_mb"] > 0.0
    assert plan["sufficient_disk_space"] is True

    # Remote download MUST fail without explicit approval
    with pytest.raises(PermissionError):
        mgr.download_source("simple_wikipedia", approved=False)

    # Offline local import works without network
    prov = mgr.import_local_source("original_conversations", "data/examples/demo_corpus")
    assert prov["offline_import"] is True
    assert len(prov["files"]) >= 3

    storage = mgr.storage_report()
    assert "original_conversations" in storage["per_source_mb"]


def test_streaming_prep_xml_bz2_and_binary_memmap(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Write a tiny MediaWiki .xml.bz2 dump plus .txt documents to test streaming
    xml_content = """<mediawiki>
      <page><title>Neural Network</title><ns>0</ns><revision><text>A neural network transforms token vectors through attention and feed-forward layers cleanly.</text></revision></page>
      <page><title>Talk:Ignore</title><ns>1</ns><revision><text>Talk pages in namespace 1 should be skipped cleanly.</text></revision></page>
    </mediawiki>"""
    with bz2.open(raw_dir / "miniwiki.xml.bz2", "wt", encoding="utf-8") as f:
        f.write(xml_content)

    lines = [
        f"Streaming document index {i}: Byte pair encoding builds subword merges cleanly."
        for i in range(1, 25)
    ]
    (raw_dir / "stream.txt").write_text("\n\n".join(lines), encoding="utf-8")

    out_dir = tmp_path / "processed"
    tok = ByteLevelBPETokenizer(TokenizerConfig(vocab_size=360, min_frequency=1))
    tok.train(lines[:10])

    prep_cfg = PreparationConfig(streaming_mode=True, train_split=0.7, val_split=0.15, test_split=0.15)
    report = prepare_dataset(raw_dir, out_dir, prep_config=prep_cfg, tokenizer=tok)
    assert report.streaming_mode is True
    assert report.retained_documents >= 20
    assert verify_prepared_dataset(report.manifest_path)["verified"] is True

    bin_res = write_binary_splits_from_manifest(report.manifest_path, tok, output_dir=out_dir)
    assert Path(bin_res["train"]["bin_path"]).exists()

    mmap_ds = MemoryMappedTokenDataset(bin_res["train"]["bin_path"], context_length=32, pad_id=tok.pad_id)
    inp, tgt, mask = mmap_ds[0]
    assert inp.shape == (32,)
    assert tgt.shape == (32,)
    assert mask.shape == (32,)

    train_ds, val_ds, stats = build_language_datasets(
        report.manifest_path, tok, context_length=32, prefer_binary=True
    )
    assert isinstance(train_ds, MemoryMappedTokenDataset)
    assert stats["unique_train_tokens"] == bin_res["train"]["total_tokens"]
    assert len(val_ds) >= 1

    bench = benchmark_preprocessing_pipeline(raw_dir, tmp_path / "bench_out", tokenizer=tok, streaming_mode=True)
    assert bench["prep_docs_per_sec"] > 0.0


def test_token_budget_recovery_compatibility_and_language_eval(tmp_path: Path) -> None:
    cfg = VEDHConfig.from_json("configs/smoke_test.json")
    cfg.training.checkpoint_dir = str(tmp_path / "ckpts")
    cfg.training.log_dir = str(tmp_path / "logs")
    cfg.training.eval_interval = 4
    cfg.training.log_interval = 2
    cfg.training.save_interval = 4

    out_dir = tmp_path / "processed"
    prep_report = prepare_dataset(
        "data/examples/demo_corpus",
        out_dir,
        prep_config=PreparationConfig(dataset_tier="demonstration", streaming_mode=False),
    )

    tok_path = tmp_path / "ckpts" / "tokenizer.json"
    train_tokenizer_from_config(cfg, prep_report.manifest_path, output_path=tok_path)
    tok = ByteLevelBPETokenizer.load(tok_path)
    write_binary_splits_from_manifest(prep_report.manifest_path, tok, output_dir=out_dir)

    ckpt_path = tmp_path / "ckpts" / "pilot_smoke.pt"
    first_run = train_language_model(
        config=cfg,
        dataset_path=prep_report.manifest_path,
        tokenizer_path=tok_path,
        max_steps_override=50,
        max_tokens_override=1200,
        output_checkpoint=ckpt_path,
        interrupt_after_step=3,
        show_dashboard=True,
    )
    assert first_run.interrupted is True
    assert first_run.steps_completed == 3
    assert first_run.unique_dataset_tokens > 0

    # Verify tokenizer compatibility guard refuses mismatched vocab size
    bad_tok = ByteLevelBPETokenizer(TokenizerConfig(vocab_size=300, min_frequency=1))
    bad_tok.train(["small mismatched vocabulary check"])
    with pytest.raises(ValueError, match="does not match trained checkpoint"):
        verify_tokenizer_checkpoint_compatibility(bad_tok, ckpt_path)

    # Resume and enforce token budget (even with large max_steps)
    resumed = train_language_model(
        config=cfg,
        dataset_path=prep_report.manifest_path,
        tokenizer_path=tok_path,
        resume_from=ckpt_path,
        max_steps_override=500,
        max_tokens_override=2000,
        output_checkpoint=ckpt_path,
    )
    assert resumed.stopped_reason == "token_budget_reached"
    assert resumed.tokens_processed >= 2000
    assert resumed.tokens_processed > resumed.unique_dataset_tokens or resumed.epochs_completed >= 1

    rendered_dash = load_and_render_dashboard(resumed.metrics_json_path)
    assert "TOKEN_BUDGET_REACHED" in rendered_dash
    assert "unique tok" in rendered_dash

    eval_report = evaluate_checkpoint_language_suite(
        checkpoint_path=ckpt_path,
        tokenizer_path=tok_path,
        dataset_path=prep_report.manifest_path,
        output_path=tmp_path / "logs" / "lang_eval.json",
        include_test_split=True,
    )
    assert "val_perplexity" in eval_report["perplexity"]
    assert "test_perplexity" in eval_report["perplexity"]
    assert len(eval_report["samples"]) == 8
    assert 0.0 <= eval_report["diversity_and_repetition"]["distinct_1"] <= 1.0


def test_expanded_decision_scenarios_isolated() -> None:
    assert len(HELD_OUT_SCENARIOS) >= 12
    iso = check_scenario_isolation(TRAIN_SCENARIOS, HELD_OUT_SCENARIOS)
    assert iso["isolated"] is True
    assert iso["max_jaccard_similarity"] < 0.65


def test_cumulative_vs_additional_budget_and_lr_realignment(tmp_path: Path) -> None:
    cfg = VEDHConfig.from_json("configs/smoke_test.json")
    cfg.training.checkpoint_dir = str(tmp_path / "ckpts")
    cfg.training.log_dir = str(tmp_path / "logs")
    cfg.training.eval_interval = 10
    cfg.training.log_interval = 5

    out_dir = tmp_path / "processed"
    prep_report = prepare_dataset(
        "data/examples/demo_corpus",
        out_dir,
        prep_config=PreparationConfig(dataset_tier="demonstration", streaming_mode=False),
    )
    tok_path = tmp_path / "ckpts" / "tokenizer.json"
    train_tokenizer_from_config(cfg, prep_report.manifest_path, output_path=tok_path)

    ckpt_path = tmp_path / "ckpts" / "pilot_stage.pt"
    r1 = train_language_model(
        config=cfg,
        dataset_path=prep_report.manifest_path,
        tokenizer_path=tok_path,
        max_tokens_override=1200,
        output_checkpoint=ckpt_path,
        save_initial=True,
    )
    assert (tmp_path / "ckpts" / "language_init.pt").exists()
    assert r1.tokens_processed >= 1200

    # Resume with additional_tokens_override (adds onto cumulative tokens)
    r2 = train_language_model(
        config=cfg,
        dataset_path=prep_report.manifest_path,
        tokenizer_path=tok_path,
        resume_from=ckpt_path,
        additional_tokens_override=1000,
        output_checkpoint=ckpt_path,
    )
    assert r2.tokens_processed >= r1.tokens_processed + 1000
    assert r2.steps_completed > r1.steps_completed

