"""Supervised training and stability comparison for the VEDH-AI decision head."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from training.dataset import build_language_datasets
from training.train_language import (
    compute_perplexity,
    evaluate_language_loss,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)
from vedh.config import VEDHConfig, detect_hardware, resolve_device_and_precision
from vedh.decision import (
    DecisionEngine,
    DecisionInput,
    RandomDecisionBaseline,
    RuleBasedDecisionBaseline,
    build_action_mask,
    format_decision_input,
)
from vedh.environment import (
    HELD_OUT_SCENARIOS,
    TRAIN_SCENARIOS,
    ScenarioSpec,
    SimulatedEnvironment,
    check_scenario_isolation,
)
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer


@dataclass
class DecisionExample:
    """Single supervised decision training/evaluation example."""

    goal: str
    observation: str
    context: str
    available_actions: List[str]
    step: int
    max_steps: int
    target_action: str


def build_synthetic_decision_examples(
    scenarios: Sequence[ScenarioSpec],
    max_steps: int = 10,
) -> List[DecisionExample]:
    """Generate supervised trajectory examples by stepping optimally through ScenarioSpecs."""
    examples: List[DecisionExample] = []
    env = SimulatedEnvironment(max_steps=max_steps)

    for spec in scenarios:
        obs = env.reset(scenario_id=spec.scenario_id)
        done = False
        while not done:
            examples.append(
                DecisionExample(
                    goal=obs.goal,
                    observation=obs.observation,
                    context=obs.context,
                    available_actions=list(obs.available_actions),
                    step=obs.step,
                    max_steps=obs.max_steps,
                    target_action=obs.optimal_action,
                )
            )
            obs, _, done, _ = env.step(obs.optimal_action)
    return examples


def _augment_synthetic_paraphrases(max_steps: int = 10) -> List[DecisionExample]:
    """Create additional synthetic non-held-out training variations across all 7 actions."""
    templates: List[Tuple[str, str, str, List[str], int, str]] = [
        (
            "Inspect disk queue saturation alert.",
            "Queue alert triggered; counters not yet read.",
            "domain=io_queue",
            ["OBSERVE", "ASK", "WAIT", "STOP"],
            0,
            "OBSERVE",
        ),
        (
            "Inspect disk queue saturation alert.",
            "Raw telemetry shows 94% write queue occupancy.",
            "step1:OBSERVE=progressed",
            ["ANALYZE", "OBSERVE", "PLAN", "STOP"],
            1,
            "ANALYZE",
        ),
        (
            "Inspect disk queue saturation alert.",
            "Root cause diagnosed: unbatched metadata flushes.",
            "step2:ANALYZE=progressed",
            ["PLAN", "ANALYZE", "RESPOND", "STOP"],
            2,
            "PLAN",
        ),
        (
            "Inspect disk queue saturation alert.",
            "Plan ready: enable write coalescing buffer.",
            "step3:PLAN=progressed",
            ["RESPOND", "PLAN", "STOP"],
            3,
            "RESPOND",
        ),
        (
            "Inspect disk queue saturation alert.",
            "Task complete: mitigation guidance delivered.",
            "step4:RESPOND=progressed",
            ["STOP"],
            4,
            "STOP",
        ),
        (
            "Export benchmark metrics summary.",
            "Target directory and schema version are unspecified and missing.",
            "domain=metrics_export",
            ["ASK", "OBSERVE", "ANALYZE", "STOP"],
            0,
            "ASK",
        ),
        (
            "Export benchmark metrics summary.",
            "Clarified parameters: export CSV to reports directory.",
            "step1:ASK=progressed",
            ["ANALYZE", "OBSERVE", "PLAN", "STOP"],
            1,
            "ANALYZE",
        ),
        (
            "Verify background tokenizer build.",
            "Tokenizer worker job is currently running and pending completion.",
            "domain=tokenizer_job",
            ["WAIT", "OBSERVE", "ASK", "STOP"],
            0,
            "WAIT",
        ),
        (
            "Verify background tokenizer build.",
            "Worker finished; raw vocabulary statistics are ready to inspect.",
            "step1:WAIT=progressed",
            ["OBSERVE", "WAIT", "ANALYZE", "STOP"],
            1,
            "OBSERVE",
        ),
        (
            "Check local index build progress.",
            "Index build is queued and still running.",
            "domain=index_build",
            ["WAIT", "OBSERVE", "ASK", "STOP"],
            0,
            "WAIT",
        ),
        (
            "Check local index build progress.",
            "Task complete: index status report delivered.",
            "step5:RESPOND=progressed",
            ["STOP"],
            5,
            "STOP",
        ),
        (
            "Summarize memory trace logs.",
            "Log filter range is unclear and missing from request.",
            "domain=log_summary",
            ["ASK", "OBSERVE", "ANALYZE", "STOP"],
            0,
            "ASK",
        ),
    ]
    return [
        DecisionExample(
            goal=g,
            observation=o,
            context=c,
            available_actions=avail,
            step=st,
            max_steps=max_steps,
            target_action=act,
        )
        for g, o, c, avail, st, act in templates
    ]


def load_decision_jsonl(path: str | Path) -> List[DecisionExample]:
    """Load supervised decision examples from a JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Decision dataset not found: {file_path}")
    examples: List[DecisionExample] = []
    with file_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            for key in ("goal", "observation", "action"):
                if key not in obj:
                    raise ValueError(f"Missing '{key}' in {file_path}:{line_num}")
            examples.append(
                DecisionExample(
                    goal=str(obj["goal"]),
                    observation=str(obj["observation"]),
                    context=str(obj.get("context", "")),
                    available_actions=list(obj.get("available_actions", [])),
                    step=int(obj.get("step", 0)),
                    max_steps=int(obj.get("max_steps", 10)),
                    target_action=str(obj["action"]),
                )
            )
    if not examples:
        raise ValueError(f"Decision dataset is empty: {file_path}")
    return examples


class DecisionDataset(Dataset[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Tokenized classification dataset for training the decision head."""

    def __init__(
        self,
        examples: Sequence[DecisionExample],
        tokenizer: ByteLevelBPETokenizer,
        actions: Sequence[str],
        context_length: int,
    ) -> None:
        self.action_to_idx = {a: i for i, a in enumerate(actions)}
        self.samples: List[Tuple[List[int], List[int], List[bool], int]] = []

        raw_items: List[Tuple[List[int], List[bool], int]] = []
        max_seen_len = 1

        for ex in examples:
            if ex.target_action not in self.action_to_idx:
                raise ValueError(f"Unknown target action: {ex.target_action}")
            prompt = format_decision_input(
                DecisionInput(
                    goal=ex.goal,
                    observation=ex.observation,
                    context=ex.context,
                    available_actions=ex.available_actions,
                    step=ex.step,
                    max_steps=ex.max_steps,
                )
            )
            ids = tokenizer.encode(
                prompt,
                add_bos=True,
                add_eos=False,
                max_length=context_length,
                pad_to_max_length=False,
            )
            max_seen_len = max(max_seen_len, len(ids))
            action_mask = build_action_mask(
                actions,
                ex.available_actions if ex.available_actions else None,
                step=ex.step,
                max_steps=ex.max_steps,
            )
            target_idx = self.action_to_idx[ex.target_action]
            raw_items.append((ids, action_mask, target_idx))

        pad_target_len = min(context_length, max_seen_len)
        for ids, action_mask, target_idx in raw_items:
            real_len = len(ids)
            attn_mask = [1] * real_len
            if real_len < pad_target_len:
                pad_len = pad_target_len - real_len
                ids = ids + [tokenizer.pad_id] * pad_len
                attn_mask = attn_mask + [0] * pad_len
            self.samples.append((ids, attn_mask, action_mask, target_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids, attn_mask, action_mask, target_idx = self.samples[idx]
        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
            torch.tensor(action_mask, dtype=torch.bool),
            torch.tensor(target_idx, dtype=torch.long),
        )


@dataclass
class DecisionTrainingResult:
    """Measured results from supervised decision-head training and held-out evaluation."""

    backbone_mode: str
    epochs: int
    train_examples: int
    eval_examples: int
    initial_train_loss: float
    final_train_loss: float
    train_accuracy: float
    held_out_accuracy: float
    random_baseline_accuracy: float
    rule_baseline_accuracy: float
    checkpoint_path: str
    elapsed_seconds: float


@torch.no_grad()
def evaluate_decision_examples(
    model: VEDHModel,
    tokenizer: ByteLevelBPETokenizer,
    examples: Sequence[DecisionExample],
    actions: Sequence[str],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate neural model alongside random and rule-based baselines on DecisionExamples."""
    was_training = model.training
    model.eval()
    ds = DecisionDataset(examples, tokenizer, actions, model.config.context_length)
    loader = DataLoader(ds, batch_size=max(1, len(ds)), shuffle=False)

    neural_correct = 0
    total_loss = 0.0
    total = 0

    for ids, attn_mask, action_mask, targets in loader:
        ids = ids.to(device)
        attn_mask = attn_mask.to(device)
        action_mask = action_mask.to(device)
        targets = targets.to(device)

        logits = model.forward_decision(ids, attention_mask=attn_mask, action_mask=action_mask)
        loss = F.cross_entropy(logits, targets)
        preds = torch.argmax(logits, dim=-1)
        neural_correct += int((preds == targets).sum().item())
        total_loss += float(loss.item()) * targets.size(0)
        total += int(targets.size(0))

    random_base = RandomDecisionBaseline(actions=actions, seed=42)
    rule_base = RuleBasedDecisionBaseline(actions=actions)
    random_correct = 0
    rule_correct = 0
    for ex in examples:
        din = DecisionInput(
            goal=ex.goal,
            observation=ex.observation,
            context=ex.context,
            available_actions=ex.available_actions,
            step=ex.step,
            max_steps=ex.max_steps,
        )
        if random_base.decide(din) == ex.target_action:
            random_correct += 1
        if rule_base.decide(din) == ex.target_action:
            rule_correct += 1

    if was_training:
        model.train()

    denom = max(1, total)
    return {
        "count": total,
        "loss": round(total_loss / denom, 6),
        "neural_accuracy": round(neural_correct / denom, 4),
        "random_baseline_accuracy": round(random_correct / denom, 4),
        "rule_baseline_accuracy": round(rule_correct / denom, 4),
    }


def _resolve_backbone_mode(config: VEDHConfig, override: Optional[str]) -> str:
    mode = override or config.decision.backbone_mode
    if override is None and config.decision.freeze_backbone and mode == "joint":
        mode = "frozen"
    if mode not in {"frozen", "joint", "reduced_lr"}:
        raise ValueError(f"Unsupported backbone_mode '{mode}'. Expected 'frozen', 'joint', or 'reduced_lr'.")
    return mode


def _build_decision_optimizer(
    model: VEDHModel,
    config: VEDHConfig,
    backbone_mode: str,
) -> Tuple[torch.optim.AdamW, List[torch.nn.Parameter]]:
    head_params: List[torch.nn.Parameter] = []
    backbone_params: List[torch.nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        if name.startswith("decision_head."):
            param.requires_grad = True
            head_params.append(param)
        elif backbone_mode == "frozen":
            param.requires_grad = False
        else:
            param.requires_grad = True
            backbone_params.append(param)

    base_lr = config.decision.learning_rate
    if backbone_mode == "frozen":
        groups = [{"params": head_params, "lr": base_lr}]
        trainable = head_params
    elif backbone_mode == "reduced_lr":
        groups = [
            {"params": head_params, "lr": base_lr},
            {"params": backbone_params, "lr": base_lr * config.decision.backbone_lr_scale},
        ]
        trainable = head_params + backbone_params
    else:
        groups = [
            {"params": head_params + backbone_params, "lr": base_lr},
        ]
        trainable = head_params + backbone_params

    optimizer = torch.optim.AdamW(groups, lr=base_lr, weight_decay=0.01)
    return optimizer, trainable


def train_decision_head(
    config: VEDHConfig,
    tokenizer_path: str | Path,
    checkpoint_in: Optional[str | Path] = None,
    decision_dataset_path: Optional[str | Path] = None,
    output_checkpoint: Optional[str | Path] = None,
    epochs_override: Optional[int] = None,
    backbone_mode_override: Optional[str] = None,
) -> DecisionTrainingResult:
    """Train the decision head independently on supervised decision trajectories."""
    set_seed(config.seed)
    check_scenario_isolation(TRAIN_SCENARIOS, HELD_OUT_SCENARIOS)

    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    if tokenizer.vocab_size != config.model.vocab_size:
        config.model.vocab_size = tokenizer.vocab_size
        config.tokenizer.vocab_size = tokenizer.vocab_size

    hardware = detect_hardware()
    device_str, _, _ = resolve_device_and_precision(config, hardware)
    device = torch.device(device_str)

    language_trained_flag = False
    language_steps_count = 0
    tokens_processed = 0
    if checkpoint_in is not None and Path(checkpoint_in).exists():
        model, loaded_cfg, payload = load_checkpoint(checkpoint_in, device=device)
        config.model = loaded_cfg.model
        language_trained_flag = bool(payload.get("language_trained", False))
        language_steps_count = int(
            payload.get("language_steps", payload.get("step", 0)) if language_trained_flag else 0
        )
        tokens_processed = int(payload.get("tokens_processed", 0))
    else:
        model = VEDHModel(config.model, config.decision).to(device)

    backbone_mode = _resolve_backbone_mode(config, backbone_mode_override)
    optimizer, trainable_params = _build_decision_optimizer(model, config, backbone_mode)

    if decision_dataset_path is not None:
        train_examples = load_decision_jsonl(decision_dataset_path)
    else:
        train_examples = (
            build_synthetic_decision_examples(
                TRAIN_SCENARIOS, max_steps=config.decision.max_steps_per_episode
            )
            + _augment_synthetic_paraphrases(max_steps=config.decision.max_steps_per_episode)
        )

    held_out_examples = build_synthetic_decision_examples(
        HELD_OUT_SCENARIOS,
        max_steps=config.decision.max_steps_per_episode,
    )

    train_ds = DecisionDataset(
        train_examples,
        tokenizer,
        config.decision.actions,
        model.config.context_length,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=min(config.decision.batch_size, len(train_ds)),
        shuffle=True,
    )

    epochs = epochs_override if epochs_override is not None else config.decision.epochs
    initial_loss: Optional[float] = None
    last_loss = float("nan")
    t0 = time.perf_counter()

    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        batches = 0
        for ids, attn_mask, action_mask, targets in train_loader:
            ids = ids.to(device)
            attn_mask = attn_mask.to(device)
            action_mask = action_mask.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_decision(ids, attention_mask=attn_mask, action_mask=action_mask)
            loss = F.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite decision loss encountered.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            batches += 1

        last_loss = epoch_loss / max(1, batches)
        if initial_loss is None:
            initial_loss = last_loss

    for param in model.parameters():
        param.requires_grad = True

    train_metrics = evaluate_decision_examples(
        model, tokenizer, train_examples, config.decision.actions, device
    )
    held_out_metrics = evaluate_decision_examples(
        model, tokenizer, held_out_examples, config.decision.actions, device
    )

    ckpt_dir = Path(config.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_path = Path(output_checkpoint) if output_checkpoint else ckpt_dir / "decision_latest.pt"
    save_checkpoint(
        save_path,
        model,
        optimizer=None,
        scheduler=None,
        scaler=None,
        config=config,
        step=epochs,
        best_val_loss=held_out_metrics["loss"],
        language_trained=language_trained_flag,
        decision_trained=True,
        language_steps=language_steps_count,
        tokens_processed=tokens_processed,
        tokenizer_path=str(tokenizer_path),
        extra={
            "backbone_mode": backbone_mode,
            "train_accuracy": train_metrics["neural_accuracy"],
            "held_out_accuracy": held_out_metrics["neural_accuracy"],
        },
    )

    log_dir = Path(config.training.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "decision_training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "backbone_mode": backbone_mode,
                "epochs": epochs,
                "train": train_metrics,
                "held_out": held_out_metrics,
                "checkpoint_path": str(save_path),
            },
            f,
            indent=2,
        )

    return DecisionTrainingResult(
        backbone_mode=backbone_mode,
        epochs=epochs,
        train_examples=len(train_examples),
        eval_examples=len(held_out_examples),
        initial_train_loss=round(initial_loss if initial_loss is not None else last_loss, 6),
        final_train_loss=round(last_loss, 6),
        train_accuracy=train_metrics["neural_accuracy"],
        held_out_accuracy=held_out_metrics["neural_accuracy"],
        random_baseline_accuracy=held_out_metrics["random_baseline_accuracy"],
        rule_baseline_accuracy=held_out_metrics["rule_baseline_accuracy"],
        checkpoint_path=str(save_path),
        elapsed_seconds=round(time.perf_counter() - t0, 3),
    )


def compare_decision_strategies(
    config: VEDHConfig,
    tokenizer_path: str | Path,
    language_checkpoint: str | Path,
    language_dataset_path: str | Path,
    epochs_override: Optional[int] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Compare frozen, joint, and reduced_lr decision training on accuracy, simulation, and LM val_loss."""
    isolation = check_scenario_isolation(TRAIN_SCENARIOS, HELD_OUT_SCENARIOS)
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    hardware = detect_hardware()
    device_str, use_amp, batch_size = resolve_device_and_precision(config, hardware)
    device = torch.device(device_str)

    base_model, base_cfg, _ = load_checkpoint(language_checkpoint, device=device)
    _, val_ds, _ = build_language_datasets(
        dataset_path=language_dataset_path,
        tokenizer=tokenizer,
        context_length=base_cfg.model.context_length,
        val_split=base_cfg.training.val_split,
        seed=base_cfg.seed,
    )
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)
    baseline_val_loss = evaluate_language_loss(
        base_model, val_loader, device, tokenizer.pad_id, use_amp
    )
    baseline_perplexity = compute_perplexity(baseline_val_loss)

    ckpt_root = Path(output_dir) if output_dir else Path(config.training.checkpoint_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    env = SimulatedEnvironment(max_steps=config.decision.max_steps_per_episode, seed=config.seed)
    held_out_specs = env.list_scenarios(held_out=True)

    modes = ("frozen", "joint", "reduced_lr")
    comparisons: List[Dict[str, Any]] = []

    for mode in modes:
        mode_ckpt = ckpt_root / f"decision_{mode}.pt"
        train_res = train_decision_head(
            config=VEDHConfig.from_dict(config.to_dict()),
            tokenizer_path=tokenizer_path,
            checkpoint_in=language_checkpoint,
            output_checkpoint=mode_ckpt,
            epochs_override=epochs_override,
            backbone_mode_override=mode,
        )
        trained_model, loaded_cfg, _ = load_checkpoint(mode_ckpt, device=device)
        post_val_loss = evaluate_language_loss(
            trained_model, val_loader, device, tokenizer.pad_id, use_amp
        )
        post_ppl = compute_perplexity(post_val_loss)

        engine = DecisionEngine(trained_model, tokenizer, loaded_cfg.decision, device=device)
        wins = 0
        for spec in held_out_specs:
            obs = env.reset(scenario_id=spec.scenario_id)
            engine.reset_history()
            done = False
            while not done:
                rec = engine.decide(
                    DecisionInput(
                        goal=obs.goal,
                        observation=obs.observation,
                        context=obs.context,
                        available_actions=obs.available_actions,
                        step=obs.step,
                        max_steps=obs.max_steps,
                    ),
                    deterministic=True,
                )
                obs, _, done, _ = env.step(rec.action)
            if env.success:
                wins += 1

        comparisons.append(
            {
                "backbone_mode": mode,
                "train_accuracy": train_res.train_accuracy,
                "held_out_decision_accuracy": train_res.held_out_accuracy,
                "simulated_task_success_rate": round(wins / max(1, len(held_out_specs)), 4),
                "simulated_episodes_succeeded": wins,
                "simulated_episodes_total": len(held_out_specs),
                "language_val_loss_before": round(baseline_val_loss, 6),
                "language_val_loss_after": round(post_val_loss, 6),
                "language_val_loss_delta": round(post_val_loss - baseline_val_loss, 6),
                "language_perplexity_after": round(post_ppl, 4),
                "checkpoint_path": str(mode_ckpt),
                "elapsed_seconds": train_res.elapsed_seconds,
            }
        )

    report = {
        "scenario_isolation": isolation,
        "baseline_language_val_loss": round(baseline_val_loss, 6),
        "baseline_language_perplexity": round(baseline_perplexity, 4),
        "strategies": comparisons,
    }
    log_dir = Path(config.training.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "decision_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
