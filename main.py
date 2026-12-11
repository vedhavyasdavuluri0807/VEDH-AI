"""Command-line interface for VEDH-AI Phase 1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import torch

from training.evaluate import evaluate_all, run_baseline_episodes, run_simulated_episodes
from training.train_decision import train_decision_head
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


def cmd_train_tokenizer(args: argparse.Namespace) -> int:
    cfg = _load_config(args.config)
    out_path = args.output or str(Path(cfg.training.checkpoint_dir) / "tokenizer.json")
    summary = train_tokenizer_from_config(cfg, dataset_path=args.dataset, output_path=out_path)
    print(json.dumps(summary, indent=2))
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
        output_checkpoint=args.output,
    )
    print(json.dumps(result.__dict__, indent=2))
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
    )
    print(json.dumps(result.__dict__, indent=2))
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
        description="VEDH-AI Phase 1 CLI: offline neural architecture, BPE tokenizer, training, and simulated decisions.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Inspect detected hardware, PyTorch/CUDA, and model parameter count.")
    p_info.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_info.set_defaults(func=cmd_info)

    p_tok = sub.add_parser("train-tokenizer", help="Train custom byte-level BPE tokenizer on local data.")
    p_tok.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_tok.add_argument("--dataset", default="data/examples/corpus.txt", help="Local .txt/.jsonl file or directory.")
    p_tok.add_argument("--output", default=None, help="Output tokenizer JSON path.")
    p_tok.set_defaults(func=cmd_train_tokenizer)

    p_lang = sub.add_parser("train-language", help="Train the decoder-only Transformer on local language data.")
    p_lang.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_lang.add_argument("--dataset", default="data/examples/corpus.txt", help="Local .txt/.jsonl file or directory.")
    p_lang.add_argument("--tokenizer", default=None, help="Path to trained tokenizer.json.")
    p_lang.add_argument("--resume", default=None, help="Checkpoint path to resume training from.")
    p_lang.add_argument("--max-steps", type=int, default=None, help="Override configured max training steps.")
    p_lang.add_argument("--output", default=None, help="Output checkpoint path.")
    p_lang.set_defaults(func=cmd_train_language)

    p_dec = sub.add_parser("train-decision", help="Train the decision-making head on synthetic decision trajectories.")
    p_dec.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_dec.add_argument("--tokenizer", default=None, help="Path to trained tokenizer.json.")
    p_dec.add_argument("--checkpoint", default=None, help="Optional language checkpoint to initialize backbone from.")
    p_dec.add_argument("--dataset", default=None, help="Optional JSONL decision dataset path.")
    p_dec.add_argument("--epochs", type=int, default=None, help="Override configured decision training epochs.")
    p_dec.add_argument("--output", default=None, help="Output decision checkpoint path.")
    p_dec.set_defaults(func=cmd_train_decision)

    p_gen = sub.add_parser("generate", help="Autoregressively generate text from a prompt.")
    p_gen.add_argument("--config", default="configs/default.json", help="Path to JSON configuration.")
    p_gen.add_argument("--tokenizer", default=None, help="Path to trained tokenizer.json.")
    p_gen.add_argument("--checkpoint", default=None, help="Checkpoint path.")
    p_gen.add_argument("--prompt", default="VEDH-AI", help="Input prompt text.")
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
    p_eval.add_argument("--dataset", default="data/examples/corpus.txt", help="Language dataset for validation loss.")
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

