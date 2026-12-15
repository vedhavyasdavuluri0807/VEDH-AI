"""Command-line interface for VEDH-AI Phase 2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import torch

from training.benchmark import run_hardware_readiness_benchmark
from training.binary_dataset import write_binary_splits_from_manifest
from training.dashboard import load_and_render_dashboard
from training.dataset_manager import DatasetManager
from training.evaluate import evaluate_all, run_baseline_episodes, run_simulated_episodes
from training.evaluate_tokenizer import benchmark_tokenizer_vocab_sizes
from training.export_safetensors import (
    export_checkpoint_to_safetensors,
    generate_parity_fixture,
)
from training.language_eval import evaluate_checkpoint_language_suite
from training.prepare_dataset import (
    PreparationConfig,
    benchmark_preprocessing_pipeline,
    prepare_dataset,
    verify_prepared_dataset,
)
from training.train_decision import compare_decision_strategies, train_decision_head
from training.train_language import load_checkpoint, train_language_model
from training.train_tokenizer import train_tokenizer_from_config
from vedh import __version__
from vedh.config import VEDHConfig, detect_hardware, resolve_device_and_precision
from vedh.generation import generate_text
from vedh.memory import EpisodicMemory
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer


def _load_config(config_path: str) -> VEDHConfig:
    return VEDHConfig.from_json(config_path)


def _resolve_tokenizer_path(config: VEDHConfig, explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit)
    return Path(config.training.checkpoint_dir) / "tokenizer.json"


def _resolve_checkpoint_path(config: VEDHConfig, explicit: Optional[str], kind: str = "language") -> Path:
    if explicit:
        return Path(explicit)
    if kind == "decision":
        candidate = Path(config.training.checkpoint_dir) / "decision_latest.pt"
        if candidate.exists():
            return candidate
    return Path(config.training.checkpoint_dir) / "language_latest.pt"


def cmd_info(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    hw = detect_hardware()
    device, mixed_precision, safe_batch = resolve_device_and_precision(cfg, hw)
    model = VEDHModel(cfg.model, cfg.decision)
    breakdown = model.parameter_breakdown()

    info_payload = {
        "project": "VEDH-AI",
        "model_name": cfg.model_name,
        "version": __version__,
        "config_path": args.config,
        "hardware": hw.to_dict(),
        "resolved_runtime": {
            "device": device,
            "mixed_precision": mixed_precision,
            "recommended_batch_size": safe_batch,
        },
        "architecture": {
            "vocab_size": cfg.model.vocab_size,
            "embed_dim": cfg.model.embed_dim,
            "num_layers": cfg.model.num_layers,
            "num_heads": cfg.model.num_heads,
            "context_length": cfg.model.context_length,
            "ffn_dim": cfg.model.ffn_dim,
            "tie_weights": cfg.model.tie_weights,
            "parameters": breakdown,
        },
    }
    print(json.dumps(info_payload, indent=2))
    return 0


def cmd_list_sources(args: argparse.Namespace) -> int:
    mgr = DatasetManager(registry_path=args.registry, cache_dir=args.cache_dir)
    print(json.dumps([s.to_dict() for s in mgr.list_sources()], indent=2))
    return 0


def cmd_plan_dataset(args: argparse.Namespace) -> int:
    mgr = DatasetManager(registry_path=args.registry, cache_dir=args.cache_dir)
    source_ids = [s.strip() for s in args.sources.split(",") if s.strip()]
    plan = mgr.plan_acquisition(source_ids)
    print(json.dumps(plan, indent=2))
    return 0


def cmd_acquire_dataset(args: argparse.Namespace) -> int:
    mgr = DatasetManager(registry_path=args.registry, cache_dir=args.cache_dir)
    if args.local_path:
        res = mgr.import_local_source(args.source_id, args.local_path)
    else:
        res = mgr.download_source(
            args.source_id,
            approved=args.approve,
            expected_sha256=args.sha256,
        )
    print(json.dumps(res, indent=2))
    return 0


def cmd_storage_report(args: argparse.Namespace) -> int:
    mgr = DatasetManager(registry_path=args.registry, cache_dir=args.cache_dir)
    print(json.dumps(mgr.storage_report(), indent=2))
    return 0


def cmd_prepare_dataset(args: argparse.Namespace) -> int:
    tok = ByteLevelBPETokenizer.load(args.tokenizer) if args.tokenizer else None
    if args.benchmark:
        bench = benchmark_preprocessing_pipeline(
            input_path=args.input,
            output_dir=args.output,
            tokenizer=tok,
            streaming_mode=args.streaming,
        )
        print(json.dumps(bench, indent=2))
        return 0

    prep_cfg = PreparationConfig(
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split,
        seed=args.seed,
        min_chars=args.min_chars,
        min_words=args.min_words,
        dataset_tier=args.tier,
        license_name=args.license,
        attribution=args.attribution,
        language=args.language,
        streaming_mode=args.streaming,
        token_budget=args.token_budget,
    )
    report = prepare_dataset(
        input_path=args.input,
        output_dir=args.output,
        prep_config=prep_cfg,
        tokenizer=tok,
    )
    binary_res = None
    if args.binary:
        if tok is None:
            print("Error: --binary requires --tokenizer.", file=sys.stderr)
            return 1
        binary_res = write_binary_splits_from_manifest(
            report.manifest_path, tok, output_dir=args.output, token_budget=args.token_budget
        )
    verification = verify_prepared_dataset(report.manifest_path)
    print(
        json.dumps(
            {
                "preparation": report.__dict__,
                "binary_splits": binary_res,
                "verification": verification,
            },
            indent=2,
        )
    )
    return 0


def cmd_write_binary(args: argparse.Namespace) -> int:
    tok = ByteLevelBPETokenizer.load(args.tokenizer)
    res = write_binary_splits_from_manifest(
        manifest_path=args.manifest,
        tokenizer=tok,
        output_dir=args.output,
        token_budget=args.token_budget,
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_eval_language(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    tok_path = _resolve_tokenizer_path(cfg, args.tokenizer)
    ckpt_path = _resolve_checkpoint_path(cfg, args.checkpoint, kind="language")
    if not tok_path.exists() or not ckpt_path.exists():
        print(f"Error: Missing tokenizer ({tok_path}) or checkpoint ({ckpt_path}).", file=sys.stderr)
        return 1
    out_path = args.output or str(Path(cfg.training.log_dir) / "language_eval_report.json")
    report = evaluate_checkpoint_language_suite(
        checkpoint_path=ckpt_path,
        tokenizer_path=tok_path,
        dataset_path=args.dataset,
        output_path=out_path,
        include_test_split=args.include_test,
    )
    print(json.dumps(report, indent=2))
    return 0


def cmd_export_safetensors(args: argparse.Namespace) -> int:
    res = export_checkpoint_to_safetensors(
        checkpoint_path=args.checkpoint,
        output_dir=args.output,
        dtype=args.dtype,
    )
    if args.parity_fixture and args.tokenizer:
        fix = generate_parity_fixture(
            checkpoint_path=args.checkpoint,
            tokenizer_path=args.tokenizer,
            output_path=args.parity_fixture,
        )
        res["parity_fixture"] = fix
    print(json.dumps(res, indent=2))
    return 0


def cmd_verify_dataset(args: argparse.Namespace) -> int:
    res = verify_prepared_dataset(args.manifest)
    print(json.dumps(res, indent=2))
    return 0


def cmd_train_tokenizer(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    out_path = args.output or str(Path(cfg.training.checkpoint_dir) / "tokenizer.json")
    summary = train_tokenizer_from_config(
        cfg,
        dataset_path=args.dataset,
        output_path=out_path,
        train_only=not args.include_eval_in_train,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_benchmark_tokenizer(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    vocab_sizes = [int(v.strip()) for v in args.vocab_sizes.split(",") if v.strip()]
    out_path = args.output or str(Path(cfg.training.log_dir) / "tokenizer_benchmark.json")
    report = benchmark_tokenizer_vocab_sizes(
        dataset_path=args.dataset,
        vocab_sizes=vocab_sizes,
        min_frequency=args.min_frequency,
        val_split=cfg.training.val_split,
        seed=cfg.seed,
        output_path=out_path,
    )
    print(json.dumps(report, indent=2))
    return 0


def cmd_train_language(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    tok_path = _resolve_tokenizer_path(cfg, args.tokenizer)
    if not tok_path.exists():
        print(
            f"Error: Tokenizer not found at '{tok_path}'. "
            f"Run `python main.py train-tokenizer --config {args.config} --dataset {args.dataset}` first.",
            file=sys.stderr,
        )
        return 1

    result = train_language_model(
        config=cfg,
        dataset_path=args.dataset,
        tokenizer_path=tok_path,
        resume_from=args.resume,
        max_steps_override=args.max_steps,
        max_tokens_override=args.max_tokens,
        additional_tokens_override=args.additional_tokens,
        max_duration_override=args.max_duration,
        output_checkpoint=args.output,
        show_dashboard=args.dashboard,
    )
    summary = dict(result.__dict__)
    summary["history_points"] = len(summary.pop("history", []))
    print(json.dumps(summary, indent=2))
    return 0


def cmd_train_decision(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    tok_path = _resolve_tokenizer_path(cfg, args.tokenizer)
    if not tok_path.exists():
        print(
            f"Error: Tokenizer not found at '{tok_path}'. "
            f"Run `python main.py train-tokenizer --config {args.config}` first.",
            file=sys.stderr,
        )
        return 1

    result = train_decision_head(
        config=cfg,
        tokenizer_path=tok_path,
        checkpoint_in=args.checkpoint,
        decision_dataset_path=args.dataset,
        output_checkpoint=args.output,
        epochs_override=args.epochs,
        backbone_mode_override=args.backbone_mode,
    )
    print(json.dumps(result.__dict__, indent=2))
    return 0


def cmd_compare_decision(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    tok_path = _resolve_tokenizer_path(cfg, args.tokenizer)
    ckpt_path = _resolve_checkpoint_path(cfg, args.checkpoint, kind="language")
    if not tok_path.exists() or not ckpt_path.exists():
        print(
            f"Error: Missing tokenizer ({tok_path}) or language checkpoint ({ckpt_path}).",
            file=sys.stderr,
        )
        return 1

    report = compare_decision_strategies(
        config=cfg,
        tokenizer_path=tok_path,
        language_checkpoint=ckpt_path,
        language_dataset_path=args.dataset,
        epochs_override=args.epochs,
    )
    print(json.dumps(report, indent=2))
    return 0


def cmd_benchmark_hardware(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    context_lengths = [int(x.strip()) for x in args.context_lengths.split(",") if x.strip()]
    out_path = args.output or str(Path(cfg.training.log_dir) / "hardware_benchmark.json")
    report = run_hardware_readiness_benchmark(
        config=cfg,
        batch_sizes=batch_sizes,
        context_lengths=context_lengths,
        steps=args.steps,
        output_path=out_path,
    )
    print(json.dumps(report, indent=2))
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    metrics_path = Path(args.metrics_file) if args.metrics_file else Path(cfg.training.log_dir) / "language_metrics.json"
    print(load_and_render_dashboard(metrics_path))
    return 0


def _load_model_for_inference(
    cfg: VEDHConfig,
    tokenizer_path: Path,
    checkpoint_path: Optional[Path],
) -> tuple[VEDHModel, ByteLevelBPETokenizer, VEDHConfig, dict]:
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at '{tokenizer_path}'. Run `python main.py train-tokenizer` first."
        )
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    hw = detect_hardware()
    device_str, _, _ = resolve_device_and_precision(cfg, hw)
    device = torch.device(device_str)

    if checkpoint_path is not None and checkpoint_path.exists():
        model, loaded_cfg, payload = load_checkpoint(checkpoint_path, device=device)
        return model, tokenizer, loaded_cfg, payload

    if tokenizer.vocab_size != cfg.model.vocab_size:
        cfg.model.vocab_size = tokenizer.vocab_size
        cfg.tokenizer.vocab_size = tokenizer.vocab_size
    model = VEDHModel(cfg.model, cfg.decision).to(device)
    payload = {"language_trained": False, "decision_trained": False, "step": 0}
    return model, tokenizer, cfg, payload


def cmd_generate(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    tok_path = _resolve_tokenizer_path(cfg, args.tokenizer)
    ckpt_path = _resolve_checkpoint_path(cfg, args.checkpoint, kind="language")

    if not ckpt_path.exists() and not args.allow_untrained:
        print(
            f"Error: Checkpoint not found at '{ckpt_path}'. "
            "Train a model first or pass --allow-untrained to sample from random weights.",
            file=sys.stderr,
        )
        return 1

    model, tokenizer, _, payload = _load_model_for_inference(
        cfg, tok_path, ckpt_path if ckpt_path.exists() else None
    )
    if not payload.get("language_trained", False):
        print("[WARNING] Generating from an UNTRAINED model (random weights).", file=sys.stderr)

    res = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    print(res.full_text)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    tok_path = _resolve_tokenizer_path(cfg, args.tokenizer)
    ckpt_path = _resolve_checkpoint_path(cfg, args.checkpoint, kind="language")

    try:
        model, tokenizer, _, payload = _load_model_for_inference(
            cfg, tok_path, ckpt_path if ckpt_path.exists() else None
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    lang_trained = bool(payload.get("language_trained", False))
    steps = int(payload.get("language_steps", payload.get("step", 0)))

    if not lang_trained:
        print(
            "[WARNING] Model is UNTRAINED (random weights). "
            "Responses will be random tokens until `train-language` is completed."
        )
    elif steps < 200:
        print(
            f"[WARNING] Model is insufficiently trained for coherent chat "
            f"(language_trained={lang_trained}, steps={steps})."
        )

    if args.prompt is not None:
        res = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(f"VEDH> {res.generated_text}")
        return 0

    print("VEDH-AI local chat (offline). Type 'exit' or 'quit' to stop.")
    while True:
        try:
            user_text = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if user_text.lower() in {"exit", "quit"}:
            break
        if not user_text:
            continue
        res = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=user_text,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
        print(f"VEDH> {res.generated_text}")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    tok_path = _resolve_tokenizer_path(cfg, args.tokenizer)
    ckpt_path = _resolve_checkpoint_path(cfg, args.checkpoint, kind="decision")

    if not ckpt_path.exists() and not args.allow_untrained:
        print(
            f"Error: Decision checkpoint not found at '{ckpt_path}'. "
            "Run `python main.py train-decision` first or pass --allow-untrained.",
            file=sys.stderr,
        )
        return 1

    model, tokenizer, loaded_cfg, payload = _load_model_for_inference(
        cfg, tok_path, ckpt_path if ckpt_path.exists() else None
    )
    if not payload.get("decision_trained", False):
        print("[WARNING] Decision head has not been trained yet.", file=sys.stderr)

    memory = EpisodicMemory(
        db_path=args.memory_db or loaded_cfg.memory.db_path,
        max_records=loaded_cfg.memory.max_records,
    )
    summary = run_simulated_episodes(
        model=model,
        tokenizer=tokenizer,
        config=loaded_cfg,
        held_out=not args.include_train_scenarios,
        memory=memory,
    )
    baselines = run_baseline_episodes(
        loaded_cfg,
        held_out=not args.include_train_scenarios,
    )
    output = {
        "episodes_run": summary.episodes_run,
        "episodes_succeeded": summary.episodes_succeeded,
        "success_rate": summary.success_rate,
        "average_reward": summary.average_reward,
        "average_steps": summary.average_steps,
        "baselines": baselines,
        "memory_records": memory.count_records(),
        "episodes": summary.episode_details,
    }
    print(json.dumps(output, indent=2))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    tok_path = _resolve_tokenizer_path(cfg, args.tokenizer)
    ckpt_path = _resolve_checkpoint_path(cfg, args.checkpoint, kind="decision")

    if not tok_path.exists():
        print(f"Error: Tokenizer not found at '{tok_path}'.", file=sys.stderr)
        return 1
    if not ckpt_path.exists():
        print(f"Error: Checkpoint not found at '{ckpt_path}'.", file=sys.stderr)
        return 1

    report = evaluate_all(
        config=cfg,
        checkpoint_path=ckpt_path,
        tokenizer_path=tok_path,
        dataset_path=args.dataset,
    )
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vedh",
        description="VEDH-AI Phase 2 CLI: offline dataset engine, BPE benchmarks, training dashboard, and simulated decisions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Inspect detected hardware, PyTorch/CUDA, and model parameter count.")
    p_info.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_info.set_defaults(func=cmd_info)

    p_lsrc = sub.add_parser("list-sources", help="List configured dataset sources, licenses, and sizes.")
    p_lsrc.add_argument("--registry", default="configs/dataset_sources.json", help="Dataset source registry JSON.")
    p_lsrc.add_argument("--cache-dir", default="data/raw/cache", help="Local raw cache directory.")
    p_lsrc.set_defaults(func=cmd_list_sources)

    p_plan = sub.add_parser("plan-dataset", help="Compute dataset acquisition plan, disk check, and license summary.")
    p_plan.add_argument("--sources", required=True, help="Comma-separated source IDs from registry.")
    p_plan.add_argument("--registry", default="configs/dataset_sources.json", help="Dataset source registry JSON.")
    p_plan.add_argument("--cache-dir", default="data/raw/cache", help="Local raw cache directory.")
    p_plan.set_defaults(func=cmd_plan_dataset)

    p_acq = sub.add_parser("acquire-dataset", help="Import local dataset or download explicitly approved dataset source.")
    p_acq.add_argument("--source-id", required=True, help="Registered source ID.")
    p_acq.add_argument("--local-path", default=None, help="Offline local path to import instead of downloading.")
    p_acq.add_argument("--approve", action="store_true", help="Explicitly approve network download for registered source.")
    p_acq.add_argument("--sha256", default=None, help="Optional expected SHA-256 hash.")
    p_acq.add_argument("--registry", default="configs/dataset_sources.json", help="Dataset source registry JSON.")
    p_acq.add_argument("--cache-dir", default="data/raw/cache", help="Local raw cache directory.")
    p_acq.set_defaults(func=cmd_acquire_dataset)

    p_stor = sub.add_parser("storage-report", help="Report local raw dataset cache usage and free disk space.")
    p_stor.add_argument("--registry", default="configs/dataset_sources.json", help="Dataset source registry JSON.")
    p_stor.add_argument("--cache-dir", default="data/raw/cache", help="Local raw cache directory.")
    p_stor.set_defaults(func=cmd_storage_report)

    p_prep = sub.add_parser("prepare-dataset", help="Clean, deduplicate, split, and verify a local dataset.")
    p_prep.add_argument("--input", default="data/examples/demo_corpus", help="Input .txt/.jsonl/.csv/.md/.xml.bz2 file or directory.")
    p_prep.add_argument("--output", default="data/processed/demo", help="Output directory for splits and manifest.json.")
    p_prep.add_argument("--tokenizer", default=None, help="Optional tokenizer.json for exact token counts / --binary.")
    p_prep.add_argument("--train-split", type=float, default=0.8, help="Training split fraction.")
    p_prep.add_argument("--val-split", type=float, default=0.1, help="Validation split fraction.")
    p_prep.add_argument("--test-split", type=float, default=0.1, help="Test split fraction.")
    p_prep.add_argument("--seed", type=int, default=42, help="Deterministic split seed.")
    p_prep.add_argument("--min-chars", type=int, default=20, help="Minimum cleaned characters per document.")
    p_prep.add_argument("--min-words", type=int, default=4, help="Minimum words per document.")
    p_prep.add_argument("--tier", default="demonstration", choices=["demonstration", "production"], help="Dataset tier label.")
    p_prep.add_argument("--license", default="Apache-2.0", help="Dataset license identifier.")
    p_prep.add_argument("--attribution", default="Original VEDH-AI local demonstration corpus", help="License attribution string.")
    p_prep.add_argument("--language", default="en", help="Primary dataset language code.")
    p_prep.add_argument("--streaming", action="store_true", help="Stream corpus directly to splits with O(1) RAM.")
    p_prep.add_argument("--binary", action="store_true", help="Also write memory-mapped uint16/uint32 .bin token files.")
    p_prep.add_argument("--token-budget", type=int, default=None, help="Optional max tokens cap.")
    p_prep.add_argument("--benchmark", action="store_true", help="Run preprocessing throughput benchmark.")
    p_prep.set_defaults(func=cmd_prepare_dataset)

    p_wbin = sub.add_parser("write-binary", help="Tokenize prepared manifest splits into memory-mapped .bin files.")
    p_wbin.add_argument("--manifest", default="data/processed/demo/manifest.json", help="Prepared manifest.json path.")
    p_wbin.add_argument("--tokenizer", required=True, help="Trained tokenizer.json path.")
    p_wbin.add_argument("--output", default=None, help="Output directory (defaults to manifest folder).")
    p_wbin.add_argument("--token-budget", type=int, default=None, help="Optional training token cap.")
    p_wbin.set_defaults(func=cmd_write_binary)

    p_leval = sub.add_parser("eval-language", help="Run reproducible prompt suite, diversity, repetition, and test perplexity eval.")
    p_leval.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_leval.add_argument("--tokenizer", default=None, help="Trained tokenizer.json path.")
    p_leval.add_argument("--checkpoint", default=None, help="Checkpoint path.")
    p_leval.add_argument("--dataset", default="data/processed/demo/manifest.json", help="Dataset or manifest.json.")
    p_leval.add_argument("--output", default=None, help="Output JSON report path.")
    p_leval.add_argument("--include-test", action="store_true", help="Also evaluate reserved test split.")
    p_leval.set_defaults(func=cmd_eval_language)

    p_exp = sub.add_parser("export-safetensors", help="Export PyTorch .pt checkpoint to Safetensors + config.json.")
    p_exp.add_argument("--checkpoint", required=True, help="Source PyTorch checkpoint (.pt).")
    p_exp.add_argument("--output", required=True, help="Output directory for model.safetensors and config.json.")
    p_exp.add_argument("--dtype", default="f32", choices=["f32", "f16"], help="Weight export dtype.")
    p_exp.add_argument("--tokenizer", default=None, help="Optional tokenizer.json to also generate parity fixture.")
    p_exp.add_argument("--parity-fixture", default=None, help="Optional parity fixture JSON output path.")
    p_exp.set_defaults(func=cmd_export_safetensors)

    p_ver = sub.add_parser("verify-dataset", help="Verify prepared dataset SHA-256 checksums and split isolation.")
    p_ver.add_argument("--manifest", default="data/processed/demo/manifest.json", help="Path to manifest.json.")
    p_ver.set_defaults(func=cmd_verify_dataset)

    p_tok = sub.add_parser("train-tokenizer", help="Train custom byte-level BPE tokenizer on local training data.")
    p_tok.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_tok.add_argument("--dataset", default="data/examples/demo_corpus", help="Dataset path or prepared manifest.json.")
    p_tok.add_argument("--output", default=None, help="Output tokenizer JSON path.")
    p_tok.add_argument("--include-eval-in-train", action="store_true", help="Disable train-split isolation (not recommended).")
    p_tok.set_defaults(func=cmd_train_tokenizer)

    p_btok = sub.add_parser("benchmark-tokenizer", help="Compare BPE vocabulary sizes (e.g. 1024, 2048, 4096) on local data.")
    p_btok.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_btok.add_argument("--dataset", default="data/examples/demo_corpus", help="Dataset path or prepared manifest.json.")
    p_btok.add_argument("--vocab-sizes", default="1024,2048,4096", help="Comma-separated vocabulary sizes to benchmark.")
    p_btok.add_argument("--min-frequency", type=int, default=2, help="Minimum pair merge frequency.")
    p_btok.add_argument("--output", default=None, help="Optional output JSON report path.")
    p_btok.set_defaults(func=cmd_benchmark_tokenizer)

    p_lang = sub.add_parser("train-language", help="Train the decoder-only Transformer on local language data.")
    p_lang.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_lang.add_argument("--dataset", default="data/examples/demo_corpus", help="Dataset path or prepared manifest.json.")
    p_lang.add_argument("--tokenizer", default=None, help="Path to trained tokenizer.json.")
    p_lang.add_argument("--resume", default=None, help="Checkpoint path to resume training from.")
    p_lang.add_argument("--max-steps", type=int, default=None, help="Override configured max training steps.")
    p_lang.add_argument("--max-tokens", type=int, default=None, help="Cumulative training token budget.")
    p_lang.add_argument("--additional-tokens", type=int, default=None, help="Additional tokens to train beyond resumed count.")
    p_lang.add_argument("--max-duration", type=float, default=None, help="Stop after this many seconds.")
    p_lang.add_argument("--output", default=None, help="Output checkpoint path.")
    p_lang.add_argument("--dashboard", action="store_true", help="Render live terminal training dashboard.")
    p_lang.set_defaults(func=cmd_train_language)

    p_dec = sub.add_parser("train-decision", help="Train the decision-making head on synthetic decision trajectories.")
    p_dec.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_dec.add_argument("--tokenizer", default=None, help="Path to trained tokenizer.json.")
    p_dec.add_argument("--checkpoint", default=None, help="Optional language checkpoint to initialize backbone from.")
    p_dec.add_argument("--dataset", default=None, help="Optional JSONL decision dataset path.")
    p_dec.add_argument("--epochs", type=int, default=None, help="Override configured decision training epochs.")
    p_dec.add_argument("--backbone-mode", choices=["frozen", "joint", "reduced_lr"], default=None, help="Backbone training strategy.")
    p_dec.add_argument("--output", default=None, help="Output decision checkpoint path.")
    p_dec.set_defaults(func=cmd_train_decision)

    p_cdec = sub.add_parser("compare-decision", help="Compare frozen, joint, and reduced_lr decision training strategies.")
    p_cdec.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_cdec.add_argument("--tokenizer", default=None, help="Path to trained tokenizer.json.")
    p_cdec.add_argument("--checkpoint", default=None, help="Base language checkpoint.")
    p_cdec.add_argument("--dataset", default="data/examples/demo_corpus", help="Language dataset for val_loss impact measurement.")
    p_cdec.add_argument("--epochs", type=int, default=None, help="Override decision epochs per strategy.")
    p_cdec.set_defaults(func=cmd_compare_decision)

    p_bench = sub.add_parser("benchmark-hardware", help="Benchmark VRAM, throughput, and stability across batch/context sizes.")
    p_bench.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_bench.add_argument("--batch-sizes", default="4,8,16", help="Comma-separated batch sizes.")
    p_bench.add_argument("--context-lengths", default="128,256,512", help="Comma-separated context lengths.")
    p_bench.add_argument("--steps", type=int, default=8, help="Measured steps per configuration.")
    p_bench.add_argument("--output", default=None, help="Output JSON report path.")
    p_bench.set_defaults(func=cmd_benchmark_hardware)

    p_dash = sub.add_parser("dashboard", help="Render latest real training metrics from language_metrics.json.")
    p_dash.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_dash.add_argument("--metrics-file", default=None, help="Explicit path to language_metrics.json.")
    p_dash.set_defaults(func=cmd_dashboard)

    p_gen = sub.add_parser("generate", help="Autoregressively generate text from a prompt.")
    p_gen.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_gen.add_argument("--tokenizer", default=None, help="Path to trained tokenizer.json.")
    p_gen.add_argument("--checkpoint", default=None, help="Checkpoint path.")
    p_gen.add_argument("--prompt", default="VEDH-7.5M", help="Input prompt text.")
    p_gen.add_argument("--max-new-tokens", type=int, default=48, help="Maximum new tokens to generate.")
    p_gen.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 for greedy).")
    p_gen.add_argument("--top-k", type=int, default=40, help="Top-k sampling cutoff.")
    p_gen.add_argument("--top-p", type=float, default=0.9, help="Nucleus top-p probability threshold.")
    p_gen.add_argument("--allow-untrained", action="store_true", help="Allow sampling from random weights.")
    p_gen.set_defaults(func=cmd_generate)

    p_chat = sub.add_parser("chat", help="Interactive or single-prompt offline chat with training status warnings.")
    p_chat.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_chat.add_argument("--tokenizer", default=None, help="Path to trained tokenizer.json.")
    p_chat.add_argument("--checkpoint", default=None, help="Checkpoint path.")
    p_chat.add_argument("--prompt", default=None, help="Optional single prompt (non-interactive).")
    p_chat.add_argument("--max-new-tokens", type=int, default=48, help="Maximum new tokens per turn.")
    p_chat.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    p_chat.add_argument("--top-k", type=int, default=40, help="Top-k cutoff.")
    p_chat.add_argument("--top-p", type=float, default=0.9, help="Top-p cutoff.")
    p_chat.set_defaults(func=cmd_chat)

    p_sim = sub.add_parser("simulate", help="Run autonomous decision episodes inside the sandboxed environment.")
    p_sim.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_sim.add_argument("--tokenizer", default=None, help="Path to trained tokenizer.json.")
    p_sim.add_argument("--checkpoint", default=None, help="Checkpoint path.")
    p_sim.add_argument("--memory-db", default=None, help="SQLite path for persistent episodic memory.")
    p_sim.add_argument("--include-train-scenarios", action="store_true", help="Evaluate train scenarios instead of held-out.")
    p_sim.add_argument("--allow-untrained", action="store_true", help="Allow running untrained decision weights.")
    p_sim.set_defaults(func=cmd_simulate)

    p_eval = sub.add_parser("evaluate", help="Evaluate language perplexity, held-out decisions, and simulation.")
    p_eval.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_eval.add_argument("--tokenizer", default=None, help="Path to trained tokenizer.json.")
    p_eval.add_argument("--checkpoint", default=None, help="Checkpoint path.")
    p_eval.add_argument("--dataset", default="data/examples/demo_corpus", help="Language dataset or manifest.json.")
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
