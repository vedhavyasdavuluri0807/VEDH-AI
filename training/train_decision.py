"""Supervised training for the VEDH-AI decision-making head."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from training.train_language import load_checkpoint, save_checkpoint, set_seed
from vedh.config import VEDHConfig, detect_hardware, resolve_device_and_precision
from vedh.decision import (
    DecisionInput,
    RandomDecisionBaseline,
    RuleBasedDecisionBaseline,
    build_action_mask,
    format_decision_input,
)
from vedh.environment import HELD_OUT_SCENARIOS, TRAIN_SCENARIOS, ScenarioSpec, SimulatedEnvironment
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
            real_len = len(ids)
            attn_mask = [1] * real_len
            if real_len < context_length:
                pad_len = context_length - real_len
                ids = ids + [tokenizer.pad_id] * pad_len
                attn_mask = attn_mask + [0] * pad_len

            action_mask = build_action_mask(
                actions,
                ex.available_actions if ex.available_actions else None,
                step=ex.step,
                max_steps=ex.max_steps,
            )
            target_idx = self.action_to_idx[ex.target_action]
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


def train_decision_head(
    config: VEDHConfig,
    tokenizer_path: str | Path,
    checkpoint_in: Optional[str | Path] = None,
    decision_dataset_path: Optional[str | Path] = None,
    output_checkpoint: Optional[str | Path] = None,
    epochs_override: Optional[int] = None,
) -> DecisionTrainingResult:
    """Train the decision head independently on supervised decision trajectories."""
    set_seed(config.seed)
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)

    if tokenizer.vocab_size != config.model.vocab_size:
        config.model.vocab_size = tokenizer.vocab_size
        config.tokenizer.vocab_size = tokenizer.vocab_size

    hardware = detect_hardware()
    device_str, _, _ = resolve_device_and_precision(config, hardware)
    device = torch.device(device_str)

    language_trained_flag = False
    language_steps_count = 0
    if checkpoint_in is not None and Path(checkpoint_in).exists():
        model, loaded_cfg, payload = load_checkpoint(checkpoint_in, device=device)
        config.model = loaded_cfg.model
        language_trained_flag = bool(payload.get("language_trained", False))
        language_steps_count = int(payload.get("language_steps", payload.get("step", 0)) if language_trained_flag else 0)
    else:
        model = VEDHModel(config.model, config.decision).to(device)

    if config.decision.freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("decision_head."):
                param.requires_grad = False

    if decision_dataset_path is not None:
        train_examples = load_decision_jsonl(decision_dataset_path)
    else:
        train_examples = (
            build_synthetic_decision_examples(TRAIN_SCENARIOS, max_steps=config.decision.max_steps_per_episode)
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

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.decision.learning_rate,
        weight_decay=0.01,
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

    # Unfreeze backbone after training so saved model remains clean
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
        tokenizer_path=str(tokenizer_path),
        extra={
            "train_accuracy": train_metrics["neural_accuracy"],
            "held_out_accuracy": held_out_metrics["neural_accuracy"],
        },
    )

    log_dir = Path(config.training.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "decision_training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "epochs": epochs,
                "train": train_metrics,
                "held_out": held_out_metrics,
                "checkpoint_path": str(save_path),
            },
            f,
            indent=2,
        )

    return DecisionTrainingResult(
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

