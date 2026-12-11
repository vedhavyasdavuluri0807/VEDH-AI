"""Local language model training pipeline for VEDH-AI."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.dataset import build_language_datasets
from vedh.config import VEDHConfig, detect_hardware, resolve_device_and_precision
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer


def set_seed(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_perplexity(loss_value: float) -> float:
    """Safely compute perplexity exp(loss) with overflow guard."""
    if not math.isfinite(loss_value):
        return float("inf")
    return float(math.exp(min(loss_value, 20.0)))


def _build_adamw_optimizer(model: VEDHModel, config: VEDHConfig) -> torch.optim.AdamW:
    """Create AdamW optimizer with decoupled weight decay (no decay on biases/LayerNorm)."""
    decay_params: List[torch.nn.Parameter] = []
    no_decay_params: List[torch.nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        if param.ndim < 2 or "ln" in name or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": config.training.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=config.training.learning_rate,
        betas=(config.training.beta1, config.training.beta2),
    )


def _cosine_lr_lambda(step: int, warmup_steps: int, max_steps: int, min_ratio: float) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_ratio
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


@torch.no_grad()
def evaluate_language_loss(
    model: VEDHModel,
    val_loader: DataLoader,
    device: torch.device,
    pad_id: int,
    use_amp: bool,
) -> float:
    """Compute average cross-entropy validation loss over the validation loader."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    batches = 0

    for input_ids, targets, attention_mask in val_loader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        attention_mask = attention_mask.to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            _, loss = model(
                input_ids,
                attention_mask=attention_mask,
                targets=targets,
                pad_id=pad_id,
            )
        if loss is not None:
            total_loss += float(loss.item())
            batches += 1

    if was_training:
        model.train()

    return total_loss / max(1, batches)


def save_checkpoint(
    path: str | Path,
    model: VEDHModel,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    scaler: Optional[torch.amp.GradScaler],
    config: VEDHConfig,
    step: int,
    best_val_loss: float,
    language_trained: bool = False,
    decision_trained: bool = False,
    language_steps: Optional[int] = None,
    tokenizer_path: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save full training state and architecture metadata to a PyTorch checkpoint."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": config.to_dict(),
        "step": step,
        "language_steps": language_steps if language_steps is not None else (step if language_trained else 0),
        "best_val_loss": best_val_loss,
        "language_trained": language_trained,
        "decision_trained": decision_trained,
        "tokenizer_path": tokenizer_path,
        "extra": extra or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[VEDHModel, VEDHConfig, Dict[str, Any]]:
    """Load VEDHModel and checkpoint metadata from disk."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = VEDHConfig.from_dict(payload["config"])
    model = VEDHModel(config.model, config.decision)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    return model, config, payload


@dataclass
class LanguageTrainingResult:
    """Summary metrics produced by a language training run."""

    steps_completed: int
    parameter_count: int
    device: str
    mixed_precision: bool
    initial_train_loss: float
    final_train_loss: float
    best_val_loss: float
    final_val_loss: float
    final_perplexity: float
    peak_gpu_memory_mb: float
    checkpoint_path: str
    dataset_stats: Dict[str, int]
    elapsed_seconds: float


def train_language_model(
    config: VEDHConfig,
    dataset_path: str | Path,
    tokenizer_path: str | Path,
    resume_from: Optional[str | Path] = None,
    max_steps_override: Optional[int] = None,
    output_checkpoint: Optional[str | Path] = None,
) -> LanguageTrainingResult:
    """Run local next-token language model training with validation and checkpointing."""
    set_seed(config.seed)
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)

    # Sync model vocab_size if tokenizer trained fewer tokens than configured ceiling
    if tokenizer.vocab_size != config.model.vocab_size:
        config.model.vocab_size = tokenizer.vocab_size
        config.tokenizer.vocab_size = tokenizer.vocab_size

    hardware = detect_hardware()
    device_str, use_amp, effective_batch = resolve_device_and_precision(config, hardware)
    device = torch.device(device_str)

    train_ds, val_ds, ds_stats = build_language_datasets(
        dataset_path=dataset_path,
        tokenizer=tokenizer,
        context_length=config.model.context_length,
        val_split=config.training.val_split,
        seed=config.seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=min(effective_batch, len(train_ds)),
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(effective_batch, len(val_ds)),
        shuffle=False,
        drop_last=False,
    )

    model = VEDHModel(config.model, config.decision).to(device)
    optimizer = _build_adamw_optimizer(model, config)

    max_steps = max_steps_override if max_steps_override is not None else config.training.max_steps
    min_ratio = config.training.min_learning_rate / max(1e-12, config.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_lambda(
            s, config.training.warmup_steps, max_steps, min_ratio
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_step = 0
    best_val_loss = float("inf")
    decision_trained_flag = False

    if resume_from is not None:
        resumed_model, _, payload = load_checkpoint(resume_from, device=device)
        model.load_state_dict(resumed_model.state_dict())
        if payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if payload.get("scaler_state_dict") is not None and use_amp:
            scaler.load_state_dict(payload["scaler_state_dict"])
        start_step = int(payload.get("step", 0))
        best_val_loss = float(payload.get("best_val_loss", float("inf")))
        decision_trained_flag = bool(payload.get("decision_trained", False))
        if max_steps <= start_step:
            raise ValueError(
                f"max_steps ({max_steps}) must be greater than resumed checkpoint step ({start_step})."
            )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ckpt_dir = Path(config.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt_path = (
        Path(output_checkpoint) if output_checkpoint else ckpt_dir / "language_latest.pt"
    )
    best_ckpt_path = ckpt_dir / "language_best.pt"

    log_dir = Path(config.training.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "language_training.jsonl"

    grad_accum = config.training.gradient_accumulation_steps
    train_iter = iter(train_loader)
    initial_train_loss: Optional[float] = None
    last_train_loss = float("nan")
    t0 = time.perf_counter()

    model.train()
    try:
        for step in range(start_step, max_steps):
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(grad_accum):
                try:
                    input_ids, targets, attention_mask = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    input_ids, targets, attention_mask = next(train_iter)

                input_ids = input_ids.to(device)
                targets = targets.to(device)
                attention_mask = attention_mask.to(device)

                with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    _, loss = model(
                        input_ids,
                        attention_mask=attention_mask,
                        targets=targets,
                        pad_id=tokenizer.pad_id,
                    )
                assert loss is not None
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss encountered at step {step + 1}.")

                scaled_loss = loss / grad_accum
                scaler.scale(scaled_loss).backward()
                accum_loss += float(loss.item()) / grad_accum

            if config.training.grad_clip > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip)

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            last_train_loss = accum_loss
            if initial_train_loss is None:
                initial_train_loss = last_train_loss

            completed_step = step + 1
            if completed_step % config.training.log_interval == 0 or completed_step == max_steps:
                current_lr = optimizer.param_groups[0]["lr"]
                entry = {
                    "step": completed_step,
                    "train_loss": round(last_train_loss, 6),
                    "lr": current_lr,
                }
                with log_file.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(entry) + "\n")

            if completed_step % config.training.eval_interval == 0 or completed_step == max_steps:
                val_loss = evaluate_language_loss(
                    model, val_loader, device, tokenizer.pad_id, use_amp
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(
                        best_ckpt_path,
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        config,
                        step=completed_step,
                        best_val_loss=best_val_loss,
                        language_trained=True,
                        decision_trained=decision_trained_flag,
                        tokenizer_path=str(tokenizer_path),
                    )

            if completed_step % config.training.save_interval == 0:
                save_checkpoint(
                    final_ckpt_path,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    config,
                    step=completed_step,
                    best_val_loss=best_val_loss,
                    language_trained=True,
                    decision_trained=decision_trained_flag,
                    tokenizer_path=str(tokenizer_path),
                )

    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" in str(exc).lower():
            if device.type == "cuda":
                torch.cuda.empty_cache()
            raise RuntimeError(
                "Out of memory during language training. "
                "Reduce training.batch_size, decrease model.context_length, "
                "increase gradient_accumulation_steps, or switch to configs/lightweight.json."
            ) from exc
        raise

    final_val_loss = evaluate_language_loss(
        model, val_loader, device, tokenizer.pad_id, use_amp
    )
    if final_val_loss < best_val_loss:
        best_val_loss = final_val_loss

    save_checkpoint(
        final_ckpt_path,
        model,
        optimizer,
        scheduler,
        scaler,
        config,
        step=max_steps,
        best_val_loss=best_val_loss,
        language_trained=True,
        decision_trained=decision_trained_flag,
        tokenizer_path=str(tokenizer_path),
    )

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
        if device.type == "cuda"
        else 0.0
    )

    return LanguageTrainingResult(
        steps_completed=max_steps,
        parameter_count=model.count_parameters(trainable_only=True),
        device=device_str,
        mixed_precision=use_amp,
        initial_train_loss=round(initial_train_loss if initial_train_loss is not None else last_train_loss, 6),
        final_train_loss=round(last_train_loss, 6),
        best_val_loss=round(best_val_loss, 6),
        final_val_loss=round(final_val_loss, 6),
        final_perplexity=round(compute_perplexity(final_val_loss), 4),
        peak_gpu_memory_mb=peak_mem_mb,
        checkpoint_path=str(final_ckpt_path),
        dataset_stats=ds_stats,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
    )
