"""Local language model training pipeline for VEDH-AI."""

from __future__ import annotations

import csv
import json
import math
import random
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.dashboard import DashboardSnapshot, TerminalTrainingDashboard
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
    tokens_processed: int = 0,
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
        "tokens_processed": tokens_processed,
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
    """Load VEDHModel and checkpoint metadata from disk (Phase 1 & Phase 2 compatible)."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = VEDHConfig.from_dict(payload["config"])
    model = VEDHModel(config.model, config.decision)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    return model, config, payload


def export_training_metrics(
    log_dir: Path,
    history: List[Dict[str, Any]],
    latest_snapshot: DashboardSnapshot,
    summary_extra: Optional[Dict[str, Any]] = None,
) -> tuple[Path, Path]:
    """Export training/validation loss, perplexity, throughput, and GPU metrics to JSON & CSV."""
    log_dir.mkdir(parents=True, exist_ok=True)
    json_path = log_dir / "language_metrics.json"
    csv_path = log_dir / "language_metrics.csv"

    json_payload = {
        "latest_snapshot": latest_snapshot.to_dict(),
        "summary": summary_extra or {},
        "history": history,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    fieldnames = [
        "step",
        "tokens_processed",
        "train_loss",
        "train_perplexity",
        "val_loss",
        "val_perplexity",
        "lr",
        "tokens_per_sec",
        "gpu_memory_mb",
        "gpu_peak_memory_mb",
        "elapsed_seconds",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({k: row.get(k) for k in fieldnames})

    return json_path, csv_path


@dataclass
class LanguageTrainingResult:
    """Summary metrics produced by a language training run."""

    steps_completed: int
    tokens_processed: int
    tokens_per_sec: float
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
    best_checkpoint_path: str
    metrics_json_path: str
    metrics_csv_path: str
    dataset_stats: Dict[str, int]
    elapsed_seconds: float
    stopped_reason: str = "completed"
    early_stopped: bool = False
    interrupted: bool = False
    history: List[Dict[str, Any]] = field(default_factory=list)


def _gpu_memory_stats(device: torch.device) -> tuple[float, float]:
    if device.type != "cuda":
        return 0.0, 0.0
    alloc = round(torch.cuda.memory_allocated(device) / (1024 ** 2), 2)
    peak = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    return alloc, peak


def _estimate_eta_seconds(
    completed_steps: int,
    start_step: int,
    max_steps: int,
    tokens_processed: int,
    start_tokens: int,
    max_tokens: Optional[int],
    elapsed_sec: float,
    max_duration_seconds: Optional[float],
) -> Optional[float]:
    etas: List[float] = []
    steps_done = completed_steps - start_step
    if steps_done > 0 and max_steps > completed_steps:
        sec_per_step = elapsed_sec / steps_done
        etas.append((max_steps - completed_steps) * sec_per_step)
    toks_done = tokens_processed - start_tokens
    if max_tokens is not None and toks_done > 0 and max_tokens > tokens_processed:
        tok_per_sec = toks_done / max(1e-9, elapsed_sec)
        etas.append((max_tokens - tokens_processed) / tok_per_sec)
    if max_duration_seconds is not None:
        etas.append(max(0.0, max_duration_seconds - elapsed_sec))
    return round(min(etas), 2) if etas else 0.0


def train_language_model(
    config: VEDHConfig,
    dataset_path: str | Path,
    tokenizer_path: str | Path,
    resume_from: Optional[str | Path] = None,
    max_steps_override: Optional[int] = None,
    max_tokens_override: Optional[int] = None,
    max_duration_override: Optional[float] = None,
    output_checkpoint: Optional[str | Path] = None,
    show_dashboard: bool = False,
    interrupt_after_step: Optional[int] = None,
) -> LanguageTrainingResult:
    """Run local next-token language model training with budgets, early stopping, and exports."""
    set_seed(config.seed)
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)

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
    max_tokens = max_tokens_override if max_tokens_override is not None else config.training.max_tokens
    max_duration = (
        max_duration_override
        if max_duration_override is not None
        else config.training.max_duration_seconds
    )

    min_ratio = config.training.min_learning_rate / max(1e-12, config.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_lambda(
            s, config.training.warmup_steps, max_steps, min_ratio
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_step = 0
    tokens_processed = 0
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
        start_step = int(payload.get("language_steps", payload.get("step", 0)))
        tokens_processed = int(payload.get("tokens_processed", 0))
        best_val_loss = float(payload.get("best_val_loss", float("inf")))
        decision_trained_flag = bool(payload.get("decision_trained", False))
        if max_steps <= start_step:
            raise ValueError(
                f"max_steps ({max_steps}) must be greater than resumed checkpoint step ({start_step})."
            )

    start_tokens = tokens_processed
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

    dashboard = TerminalTrainingDashboard() if show_dashboard else None
    grad_accum = config.training.gradient_accumulation_steps
    train_iter = iter(train_loader)
    initial_train_loss: Optional[float] = None
    last_train_loss = float("nan")
    last_val_loss: Optional[float] = None
    history: List[Dict[str, Any]] = []
    no_improve_evals = 0
    early_stopped = False
    interrupted = False
    stopped_reason = "max_steps_reached"
    completed_step = start_step
    param_count = model.count_parameters(trainable_only=True)

    interrupt_requested = False
    previous_sigint = signal.getsignal(signal.SIGINT)

    def _sigint_handler(signum: int, frame: Any) -> None:
        nonlocal interrupt_requested
        interrupt_requested = True

    try:
        signal.signal(signal.SIGINT, _sigint_handler)
    except ValueError:
        # Running inside a non-main thread (e.g., certain test runners)
        pass

    t0 = time.perf_counter()
    model.train()

    try:
        for step in range(start_step, max_steps):
            if interrupt_requested:
                interrupted = True
                stopped_reason = "interrupted"
                break

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            step_tokens = 0

            for _ in range(grad_accum):
                try:
                    input_ids, targets, attention_mask = next(train_iter)
                except StopIteration:
                    train_iter = iter(train_loader)
                    input_ids, targets, attention_mask = next(train_iter)

                input_ids = input_ids.to(device)
                targets = targets.to(device)
                attention_mask = attention_mask.to(device)
                step_tokens += int(attention_mask.sum().item())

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

            completed_step = step + 1
            tokens_processed += step_tokens
            last_train_loss = accum_loss
            if initial_train_loss is None:
                initial_train_loss = last_train_loss

            elapsed_sec = max(1e-6, time.perf_counter() - t0)
            toks_per_sec = round((tokens_processed - start_tokens) / elapsed_sec, 2)
            gpu_alloc_mb, gpu_peak_mb = _gpu_memory_stats(device)
            current_lr = optimizer.param_groups[0]["lr"]

            should_eval = (
                completed_step % config.training.eval_interval == 0
                or completed_step == max_steps
            )
            if should_eval:
                last_val_loss = evaluate_language_loss(
                    model, val_loader, device, tokenizer.pad_id, use_amp
                )
                if last_val_loss < (best_val_loss - config.training.early_stopping_min_delta):
                    best_val_loss = last_val_loss
                    no_improve_evals = 0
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
                        language_steps=completed_step,
                        tokens_processed=tokens_processed,
                        tokenizer_path=str(tokenizer_path),
                    )
                else:
                    no_improve_evals += 1
                    if (
                        config.training.early_stopping_patience > 0
                        and no_improve_evals >= config.training.early_stopping_patience
                    ):
                        early_stopped = True
                        stopped_reason = "early_stopping"

            should_log = (
                completed_step % config.training.log_interval == 0
                or should_eval
                or completed_step == max_steps
            )
            if should_log:
                val_ppl = compute_perplexity(last_val_loss) if last_val_loss is not None else None
                row = {
                    "step": completed_step,
                    "tokens_processed": tokens_processed,
                    "train_loss": round(last_train_loss, 6),
                    "train_perplexity": round(compute_perplexity(last_train_loss), 4),
                    "val_loss": round(last_val_loss, 6) if last_val_loss is not None else None,
                    "val_perplexity": round(val_ppl, 4) if val_ppl is not None else None,
                    "lr": current_lr,
                    "tokens_per_sec": toks_per_sec,
                    "gpu_memory_mb": gpu_alloc_mb,
                    "gpu_peak_memory_mb": gpu_peak_mb,
                    "elapsed_seconds": round(elapsed_sec, 3),
                }
                history.append(row)
                with log_file.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(row) + "\n")

                if dashboard is not None:
                    progress = round((completed_step / max(1, max_steps)) * 100.0, 1)
                    snap = DashboardSnapshot(
                        model_name=config.model_name,
                        parameter_count=param_count,
                        device=device_str,
                        current_step=completed_step,
                        max_steps=max_steps,
                        progress_pct=progress,
                        tokens_processed=tokens_processed,
                        max_tokens=max_tokens,
                        train_loss=last_train_loss,
                        val_loss=last_val_loss,
                        perplexity=val_ppl,
                        learning_rate=current_lr,
                        tokens_per_sec=toks_per_sec,
                        gpu_memory_mb=gpu_alloc_mb,
                        gpu_peak_memory_mb=gpu_peak_mb,
                        elapsed_seconds=elapsed_sec,
                        eta_seconds=_estimate_eta_seconds(
                            completed_step,
                            start_step,
                            max_steps,
                            tokens_processed,
                            start_tokens,
                            max_tokens,
                            elapsed_sec,
                            max_duration,
                        ),
                        status="running",
                    )
                    dashboard.update(snap)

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
                    language_steps=completed_step,
                    tokens_processed=tokens_processed,
                    tokenizer_path=str(tokenizer_path),
                )

            if interrupt_after_step is not None and completed_step >= interrupt_after_step:
                interrupted = True
                stopped_reason = "interrupted"
                break

            if max_tokens is not None and tokens_processed >= max_tokens:
                stopped_reason = "token_budget_reached"
                break

            if max_duration is not None and elapsed_sec >= max_duration:
                stopped_reason = "duration_budget_reached"
                break

            if early_stopped or interrupt_requested:
                if interrupt_requested:
                    interrupted = True
                    stopped_reason = "interrupted"
                break

    except KeyboardInterrupt:
        interrupted = True
        stopped_reason = "interrupted"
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
    finally:
        try:
            signal.signal(signal.SIGINT, previous_sigint)
        except (ValueError, TypeError):
            pass

    final_val_loss = evaluate_language_loss(
        model, val_loader, device, tokenizer.pad_id, use_amp
    )
    if final_val_loss < best_val_loss:
        best_val_loss = final_val_loss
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
            language_steps=completed_step,
            tokens_processed=tokens_processed,
            tokenizer_path=str(tokenizer_path),
        )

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
        language_steps=completed_step,
        tokens_processed=tokens_processed,
        tokenizer_path=str(tokenizer_path),
        extra={"stopped_reason": stopped_reason, "interrupted": interrupted},
    )

    total_elapsed = max(1e-6, time.perf_counter() - t0)
    avg_tok_per_sec = round((tokens_processed - start_tokens) / total_elapsed, 2)
    gpu_alloc_mb, peak_mem_mb = _gpu_memory_stats(device)
    final_ppl = round(compute_perplexity(final_val_loss), 4)

    final_snapshot = DashboardSnapshot(
        model_name=config.model_name,
        parameter_count=param_count,
        device=device_str,
        current_step=completed_step,
        max_steps=max_steps,
        progress_pct=round((completed_step / max(1, max_steps)) * 100.0, 1),
        tokens_processed=tokens_processed,
        max_tokens=max_tokens,
        train_loss=last_train_loss if math.isfinite(last_train_loss) else final_val_loss,
        val_loss=final_val_loss,
        perplexity=final_ppl,
        learning_rate=optimizer.param_groups[0]["lr"],
        tokens_per_sec=avg_tok_per_sec,
        gpu_memory_mb=gpu_alloc_mb,
        gpu_peak_memory_mb=peak_mem_mb,
        elapsed_seconds=round(total_elapsed, 3),
        eta_seconds=0.0,
        status=stopped_reason,
    )
    if dashboard is not None:
        dashboard.update(final_snapshot)

    metrics_json_path, metrics_csv_path = export_training_metrics(
        log_dir=log_dir,
        history=history,
        latest_snapshot=final_snapshot,
        summary_extra={
            "stopped_reason": stopped_reason,
            "early_stopped": early_stopped,
            "interrupted": interrupted,
            "dataset_stats": ds_stats,
        },
    )

    return LanguageTrainingResult(
        steps_completed=completed_step,
        tokens_processed=tokens_processed,
        tokens_per_sec=avg_tok_per_sec,
        parameter_count=param_count,
        device=device_str,
        mixed_precision=use_amp,
        initial_train_loss=round(
            initial_train_loss if initial_train_loss is not None else final_val_loss, 6
        ),
        final_train_loss=round(
            last_train_loss if math.isfinite(last_train_loss) else final_val_loss, 6
        ),
        best_val_loss=round(best_val_loss, 6),
        final_val_loss=round(final_val_loss, 6),
        final_perplexity=final_ppl,
        peak_gpu_memory_mb=peak_mem_mb,
        checkpoint_path=str(final_ckpt_path),
        best_checkpoint_path=str(best_ckpt_path),
        metrics_json_path=str(metrics_json_path),
        metrics_csv_path=str(metrics_csv_path),
        dataset_stats=ds_stats,
        elapsed_seconds=round(total_elapsed, 3),
        stopped_reason=stopped_reason,
        early_stopped=early_stopped,
        interrupted=interrupted,
        history=history,
    )
