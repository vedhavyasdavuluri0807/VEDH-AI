"""Reliable local language model training pipeline for VEDH-AI."""

from __future__ import annotations

import csv
import json
import math
import os
import random
import shutil
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.dashboard import DashboardSnapshot, TerminalTrainingDashboard
from training.dataset import build_language_datasets
from training.train_tokenizer import verify_tokenizer_checkpoint_compatibility
from vedh.config import VEDHConfig, detect_hardware, resolve_device_and_precision
from vedh.generation import generate_text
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


def check_disk_space(target_dir: str | Path, min_free_mb: float = 128.0) -> float:
    """Ensure sufficient free disk space before writing checkpoints or logs."""
    path = Path(target_dir)
    path.mkdir(parents=True, exist_ok=True)
    free_mb = shutil.disk_usage(path).free / (1024 ** 2)
    if free_mb < min_free_mb:
        raise RuntimeError(
            f"Insufficient disk space in '{path}': {free_mb:.1f} MB free < {min_free_mb:.1f} MB required."
        )
    return round(free_mb, 2)


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in state["cuda"]])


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
    amp_dtype: torch.dtype = torch.float16,
) -> float:
    """Compute average cross-entropy validation loss over a DataLoader."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    batches = 0

    for input_ids, targets, attention_mask in val_loader:
        input_ids = input_ids.to(device)
        targets = targets.to(device)
        attention_mask = attention_mask.to(device)

        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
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
    epoch: int = 1,
    batch_in_epoch: int = 0,
    tokenizer_path: Optional[str] = None,
    save_rng: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Atomically save full training state (never overwrites an existing checkpoint on failure)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    check_disk_space(out_path.parent, min_free_mb=64.0)

    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": config.to_dict(),
        "step": step,
        "language_steps": language_steps if language_steps is not None else (step if language_trained else 0),
        "tokens_processed": tokens_processed,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "best_val_loss": best_val_loss,
        "language_trained": language_trained,
        "decision_trained": decision_trained,
        "tokenizer_path": tokenizer_path,
        "rng_state": _capture_rng_state() if save_rng else None,
        "extra": extra or {},
    }

    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    try:
        torch.save(payload, tmp_path)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise OSError(f"Temporary checkpoint {tmp_path} was empty.")
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[VEDHModel, VEDHConfig, Dict[str, Any]]:
    """Load VEDHModel and checkpoint metadata from disk (Phase 1, 2, & 3 compatible)."""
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
        "epoch",
        "tokens_processed",
        "unique_dataset_tokens",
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
    epochs_completed: int
    unique_dataset_tokens: int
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
    overflow_skips: int
    checkpoint_path: str
    best_checkpoint_path: str
    metrics_json_path: str
    metrics_csv_path: str
    dataset_stats: Dict[str, int]
    elapsed_seconds: float
    stopped_reason: str = "completed"
    early_stopped: bool = False
    interrupted: bool = False
    oom_recoveries: int = 0
    active_micro_batch_size: int = 0
    active_grad_accumulation_steps: int = 0
    effective_batch_size: int = 0
    gradient_checkpointing: bool = False
    amp_dtype: str = "fp16"
    oom_events: List[Dict[str, Any]] = field(default_factory=list)
    generated_samples: List[Dict[str, Any]] = field(default_factory=list)
    history: List[Dict[str, Any]] = field(default_factory=list)


def _resolve_amp_settings(
    config: VEDHConfig,
    device: torch.device,
    use_amp: bool,
) -> tuple[bool, torch.dtype, bool, str]:
    """Resolve autocast enablement, dtype, GradScaler enablement, and precision label."""
    requested = config.training.amp_dtype.lower()
    if not use_amp or device.type != "cuda" or requested == "fp32":
        return False, torch.float32, False, "fp32"
    if requested == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False, "bf16"
        return True, torch.float16, True, "fp16"
    return True, torch.float16, True, "fp16"


def _cap_step_batch_to_remaining_tokens(
    step_x: torch.Tensor,
    step_y: torch.Tensor,
    step_m: torch.Tensor,
    remaining_tokens: int,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Trim or mask trailing tokens so the final step respects exact max_tokens."""
    total_active = int(step_m.sum().item())
    if remaining_tokens <= 0 or total_active <= remaining_tokens:
        return step_x, step_y, step_m, total_active

    masked_y = step_y.clone()
    masked_m = step_m.clone()
    kept_rows = []
    budget = remaining_tokens
    for r in range(step_x.size(0)):
        if budget <= 0:
            break
        row_active = int(masked_m[r].sum().item())
        if row_active <= budget:
            budget -= row_active
            kept_rows.append(r)
            continue
        seen = 0
        for c in range(masked_m.size(1)):
            if masked_m[r, c].item() != 0:
                if seen < budget:
                    seen += 1
                else:
                    masked_m[r, c] = 0
                    masked_y[r, c] = pad_id
        budget = 0
        kept_rows.append(r)

    if not kept_rows:
        return step_x[:1], masked_y[:1], masked_m[:1], int(masked_m[:1].sum().item())
    idx = torch.tensor(kept_rows, dtype=torch.long)
    out_x = step_x.index_select(0, idx)
    out_y = masked_y.index_select(0, idx)
    out_m = masked_m.index_select(0, idx)
    return out_x, out_y, out_m, int(out_m.sum().item())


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
    if max_tokens is None and steps_done > 0 and max_steps > completed_steps:
        sec_per_step = elapsed_sec / steps_done
        etas.append((max_steps - completed_steps) * sec_per_step)
    toks_done = tokens_processed - start_tokens
    if max_tokens is not None and toks_done > 0 and max_tokens > tokens_processed:
        tok_per_sec = toks_done / max(1e-9, elapsed_sec)
        etas.append((max_tokens - tokens_processed) / tok_per_sec)
    if max_duration_seconds is not None:
        etas.append(max(0.0, max_duration_seconds - elapsed_sec))
    return round(min(etas), 2) if etas else 0.0


def _make_epoch_loader(
    dataset: Any,
    batch_size: int,
    seed: int,
    epoch: int,
) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed + epoch)
    return DataLoader(
        dataset,
        batch_size=min(batch_size, len(dataset)),
        shuffle=True,
        drop_last=False,
        generator=gen,
    )


def train_language_model(
    config: VEDHConfig,
    dataset_path: str | Path,
    tokenizer_path: str | Path,
    resume_from: Optional[str | Path] = None,
    max_steps_override: Optional[int] = None,
    max_tokens_override: Optional[int] = None,
    additional_tokens_override: Optional[int] = None,
    max_duration_override: Optional[float] = None,
    output_checkpoint: Optional[str | Path] = None,
    show_dashboard: bool = False,
    interrupt_after_step: Optional[int] = None,
    sample_prompt: str = "VEDH-7.5M",
    save_initial: bool = True,
    oom_fault_injector: Optional[Callable[[int, int, int, int], None]] = None,
) -> LanguageTrainingResult:
    """Run reliable local next-token language training with full state restoration."""
    set_seed(config.seed)
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)

    if resume_from is not None:
        verify_tokenizer_checkpoint_compatibility(tokenizer, resume_from)
    elif tokenizer.vocab_size != config.model.vocab_size:
        config.model.vocab_size = tokenizer.vocab_size
        config.tokenizer.vocab_size = tokenizer.vocab_size

    check_disk_space(config.training.checkpoint_dir, min_free_mb=128.0)

    hardware = detect_hardware()
    device_str, resolved_amp, loader_micro_batch = resolve_device_and_precision(config, hardware)
    device = torch.device(device_str)
    use_amp, amp_torch_dtype, use_scaler, amp_label = _resolve_amp_settings(
        config, device, resolved_amp
    )

    train_ds, val_ds, ds_stats = build_language_datasets(
        dataset_path=dataset_path,
        tokenizer=tokenizer,
        context_length=config.model.context_length,
        val_split=config.training.val_split,
        seed=config.seed,
    )
    unique_dataset_tokens = int(ds_stats.get("unique_train_tokens", 0))

    val_loader = DataLoader(
        val_ds,
        batch_size=min(loader_micro_batch, len(val_ds)),
        shuffle=False,
        drop_last=False,
    )

    model = VEDHModel(config.model, config.decision).to(device)
    optimizer = _build_adamw_optimizer(model, config)

    start_step = 0
    tokens_processed = 0
    epoch = 1
    batch_in_epoch = 0
    best_val_loss = float("inf")
    decision_trained_flag = False
    resumed_payload: Optional[Dict[str, Any]] = None

    active_micro_batch = loader_micro_batch
    active_grad_accum = config.training.gradient_accumulation_steps
    active_grad_ckpt = bool(config.training.gradient_checkpointing)
    loader_grad_accum = config.training.gradient_accumulation_steps

    if resume_from is not None:
        resumed_model, _, resumed_payload = load_checkpoint(resume_from, device=device)
        model.load_state_dict(resumed_model.state_dict())
        if resumed_payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(resumed_payload["optimizer_state_dict"])
        start_step = int(resumed_payload.get("language_steps", resumed_payload.get("step", 0)))
        tokens_processed = int(resumed_payload.get("tokens_processed", 0))
        epoch = int(resumed_payload.get("epoch", 1))
        batch_in_epoch = int(resumed_payload.get("batch_in_epoch", 0))
        best_val_loss = float(resumed_payload.get("best_val_loss", float("inf")))
        decision_trained_flag = bool(resumed_payload.get("decision_trained", False))
        extra_res = resumed_payload.get("extra", {})
        loader_micro_batch = int(extra_res.get("loader_micro_batch", loader_micro_batch))
        loader_grad_accum = int(extra_res.get("loader_grad_accum", loader_grad_accum))
        active_micro_batch = int(extra_res.get("active_micro_batch", active_micro_batch))
        active_grad_accum = int(extra_res.get("active_grad_accum", active_grad_accum))
        active_grad_ckpt = bool(extra_res.get("active_grad_checkpointing", active_grad_ckpt))

    max_tokens = max_tokens_override if max_tokens_override is not None else config.training.max_tokens
    if additional_tokens_override is not None:
        if additional_tokens_override <= 0:
            raise ValueError("additional_tokens_override must be positive.")
        max_tokens = tokens_processed + additional_tokens_override

    max_duration = (
        max_duration_override
        if max_duration_override is not None
        else config.training.max_duration_seconds
    )

    approx_tokens_per_step = max(
        1, loader_micro_batch * config.model.context_length * loader_grad_accum
    )
    max_steps = max_steps_override if max_steps_override is not None else config.training.max_steps
    schedule_horizon_steps = max_steps
    if max_tokens is not None and max_steps_override is None:
        # Calibrate cumulative cosine schedule & step ceiling to the token budget
        required_steps = math.ceil(max_tokens / approx_tokens_per_step)
        schedule_horizon_steps = max(1, required_steps)
        max_steps = max(max_steps, required_steps + 100)

    if resume_from is not None and max_steps <= start_step:
        raise ValueError(
            f"max_steps ({max_steps}) must be greater than resumed checkpoint step ({start_step})."
        )

    min_ratio = config.training.min_learning_rate / max(1e-12, config.training.learning_rate)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_lr_lambda(
            s, config.training.warmup_steps, schedule_horizon_steps, min_ratio
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if resumed_payload is not None:
        saved_horizon = int(resumed_payload.get("extra", {}).get("schedule_horizon_steps", 0))
        if resumed_payload.get("scheduler_state_dict") is not None and saved_horizon == schedule_horizon_steps:
            scheduler.load_state_dict(resumed_payload["scheduler_state_dict"])
            # LambdaLR.__init__ resets param_groups[*]["lr"] to step 0 before load_state_dict; restore active LR
            last_lrs = scheduler.get_last_lr()
            for pg, restored_lr in zip(optimizer.param_groups, last_lrs):
                pg["lr"] = restored_lr
        elif start_step > 0:
            # Re-align scheduler step count to new cumulative token milestone without restarting LR warmup
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda s: _cosine_lr_lambda(
                    s, config.training.warmup_steps, schedule_horizon_steps, min_ratio
                ),
                last_epoch=start_step - 1,
            )
        if resumed_payload.get("scaler_state_dict") is not None and use_scaler:
            scaler.load_state_dict(resumed_payload["scaler_state_dict"])
        _restore_rng_state(resumed_payload.get("rng_state"))

    start_tokens = tokens_processed
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ckpt_dir = Path(config.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt_path = (
        Path(output_checkpoint) if output_checkpoint else ckpt_dir / "language_latest.pt"
    )
    best_ckpt_path = ckpt_dir / "language_best.pt"
    init_ckpt_path = ckpt_dir / "language_init.pt"

    state_extra_base = {
        "schedule_horizon_steps": schedule_horizon_steps,
        "loader_micro_batch": loader_micro_batch,
        "loader_grad_accum": loader_grad_accum,
        "active_micro_batch": active_micro_batch,
        "active_grad_accum": active_grad_accum,
        "active_grad_checkpointing": active_grad_ckpt,
        "amp_dtype": amp_label,
    }

    if save_initial and resume_from is None:
        init_val_loss = evaluate_language_loss(
            model, val_loader, device, tokenizer.pad_id, use_amp, amp_torch_dtype
        )
        best_val_loss = init_val_loss
        save_checkpoint(
            init_ckpt_path,
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            step=0,
            best_val_loss=init_val_loss,
            language_trained=False,
            decision_trained=False,
            language_steps=0,
            tokens_processed=0,
            epoch=1,
            batch_in_epoch=0,
            tokenizer_path=str(tokenizer_path),
            extra=dict(state_extra_base),
        )

    log_dir = Path(config.training.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "language_training.jsonl"

    dashboard = TerminalTrainingDashboard() if show_dashboard else None
    train_loader = _make_epoch_loader(train_ds, loader_micro_batch, config.seed, epoch)
    train_iter = iter(train_loader)
    for _ in range(batch_in_epoch):
        try:
            next(train_iter)
        except StopIteration:
            epoch += 1
            batch_in_epoch = 0
            train_loader = _make_epoch_loader(train_ds, loader_micro_batch, config.seed, epoch)
            train_iter = iter(train_loader)
            break

    initial_train_loss: Optional[float] = None
    last_train_loss = float("nan")
    last_val_loss: Optional[float] = None
    history: List[Dict[str, Any]] = []
    generated_samples: List[Dict[str, Any]] = []
    latest_sample_text = ""
    no_improve_evals = 0
    overflow_skips = 0
    oom_recoveries = 0
    oom_events: List[Dict[str, Any]] = []
    early_stopped = False
    interrupted = False
    stopped_reason = "max_steps_reached"
    completed_step = start_step
    param_count = model.count_parameters(trainable_only=True)
    dataset_label = Path(dataset_path).parent.name if Path(dataset_path).name == "manifest.json" else Path(dataset_path).name

    interrupt_requested = False
    previous_sigint = signal.getsignal(signal.SIGINT)

    def _sigint_handler(signum: int, frame: Any) -> None:
        nonlocal interrupt_requested
        interrupt_requested = True

    try:
        signal.signal(signal.SIGINT, _sigint_handler)
    except ValueError:
        pass

    t0 = time.perf_counter()
    model.train()

    try:
        for step in range(start_step, max_steps):
            if interrupt_requested:
                interrupted = True
                stopped_reason = "interrupted"
                break

            # Collect this step's logical sample batch on CPU before touching GPU/optimizer
            cpu_x_list: List[torch.Tensor] = []
            cpu_y_list: List[torch.Tensor] = []
            cpu_m_list: List[torch.Tensor] = []
            next_epoch = epoch
            next_batch_in_epoch = batch_in_epoch
            for _ in range(loader_grad_accum):
                try:
                    xb_cpu, yb_cpu, mb_cpu = next(train_iter)
                except StopIteration:
                    next_epoch += 1
                    next_batch_in_epoch = 0
                    train_loader = _make_epoch_loader(
                        train_ds, loader_micro_batch, config.seed, next_epoch
                    )
                    train_iter = iter(train_loader)
                    xb_cpu, yb_cpu, mb_cpu = next(train_iter)
                next_batch_in_epoch += 1
                cpu_x_list.append(xb_cpu)
                cpu_y_list.append(yb_cpu)
                cpu_m_list.append(mb_cpu)

            step_x = torch.cat(cpu_x_list, dim=0)
            step_y = torch.cat(cpu_y_list, dim=0)
            step_m = torch.cat(cpu_m_list, dim=0)
            if max_tokens is not None:
                remaining_tokens = max(0, max_tokens - tokens_processed)
                if remaining_tokens == 0:
                    stopped_reason = "token_budget_reached"
                    break
                step_x, step_y, step_m, step_tokens = _cap_step_batch_to_remaining_tokens(
                    step_x, step_y, step_m, remaining_tokens, tokenizer.pad_id
                )
            else:
                step_tokens = int(step_m.sum().item())

            n_step_samples = int(step_x.size(0))
            step_committed = False
            attempt = 0

            while not step_committed:
                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                non_finite_microbatch = False
                chunk_ranges = [
                    (s, min(s + active_micro_batch, n_step_samples))
                    for s in range(0, n_step_samples, active_micro_batch)
                ]
                active_grad_accum = len(chunk_ranges)

                try:
                    for chunk_idx, (c_start, c_end) in enumerate(chunk_ranges):
                        if oom_fault_injector is not None:
                            oom_fault_injector(step + 1, attempt, chunk_idx, active_micro_batch)

                        input_ids = step_x[c_start:c_end].to(device)
                        targets = step_y[c_start:c_end].to(device)
                        attention_mask = step_m[c_start:c_end].to(device)
                        chunk_tokens = max(1, int(attention_mask.sum().item()))
                        loss_weight = float(chunk_tokens) / float(max(1, step_tokens))

                        with torch.amp.autocast(
                            device_type="cuda", dtype=amp_torch_dtype, enabled=use_amp
                        ):
                            _, loss = model(
                                input_ids,
                                attention_mask=attention_mask,
                                targets=targets,
                                pad_id=tokenizer.pad_id,
                                gradient_checkpointing=active_grad_ckpt,
                            )
                        assert loss is not None
                        if not torch.isfinite(loss):
                            non_finite_microbatch = True
                            break

                        scaled_loss = loss * loss_weight
                        scaler.scale(scaled_loss).backward()
                        accum_loss += float(loss.item()) * loss_weight

                    if non_finite_microbatch:
                        optimizer.zero_grad(set_to_none=True)
                        overflow_skips += 1
                        if overflow_skips >= 5:
                            raise FloatingPointError(
                                f"Repeated non-finite loss ({overflow_skips} skips) at step {step + 1}."
                            )
                        epoch = next_epoch
                        batch_in_epoch = next_batch_in_epoch
                        step_committed = True
                        break

                    if config.training.grad_clip > 0.0:
                        scaler.unscale_(optimizer)
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(), config.training.grad_clip
                        )
                        if not torch.isfinite(grad_norm):
                            optimizer.zero_grad(set_to_none=True)
                            scaler.update()
                            overflow_skips += 1
                            epoch = next_epoch
                            batch_in_epoch = next_batch_in_epoch
                            step_committed = True
                            break

                    prev_scale = scaler.get_scale() if use_scaler else 1.0
                    scaler.step(optimizer)
                    scaler.update()
                    if use_scaler and scaler.get_scale() < prev_scale:
                        overflow_skips += 1
                    else:
                        scheduler.step()

                    epoch = next_epoch
                    batch_in_epoch = next_batch_in_epoch
                    step_committed = True

                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                    if (
                        not isinstance(exc, torch.cuda.OutOfMemoryError)
                        and "out of memory" not in str(exc).lower()
                    ):
                        raise
                    optimizer.zero_grad(set_to_none=True)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    old_mb = active_micro_batch
                    old_accum = active_grad_accum
                    old_ckpt = active_grad_ckpt
                    if active_micro_batch > 1:
                        active_micro_batch = max(1, active_micro_batch // 2)
                        active_grad_accum = math.ceil(n_step_samples / active_micro_batch)
                        action = "reduce_micro_batch"
                    elif not active_grad_ckpt:
                        active_grad_ckpt = True
                        action = "enable_gradient_checkpointing"
                    else:
                        raise RuntimeError(
                            "Out of memory during language training even at micro_batch=1 with gradient checkpointing. "
                            "Decrease model.context_length or switch to configs/lightweight.json."
                        ) from exc

                    oom_recoveries += 1
                    attempt += 1
                    oom_events.append(
                        {
                            "step": step + 1,
                            "attempt": attempt,
                            "action": action,
                            "old_micro_batch": old_mb,
                            "new_micro_batch": active_micro_batch,
                            "old_grad_accum": old_accum,
                            "new_grad_accum": active_grad_accum,
                            "old_grad_checkpointing": old_ckpt,
                            "new_grad_checkpointing": active_grad_ckpt,
                            "replayed_samples": n_step_samples,
                        }
                    )

            if non_finite_microbatch or (
                config.training.grad_clip > 0.0 and "grad_norm" in locals() and not torch.isfinite(grad_norm)
            ):
                continue

            completed_step = step + 1
            tokens_processed += step_tokens
            last_train_loss = accum_loss
            if initial_train_loss is None:
                initial_train_loss = last_train_loss

            state_extra_base["active_micro_batch"] = active_micro_batch
            state_extra_base["active_grad_accum"] = active_grad_accum
            state_extra_base["active_grad_checkpointing"] = active_grad_ckpt

            elapsed_sec = max(1e-6, time.perf_counter() - t0)
            toks_per_sec = round((tokens_processed - start_tokens) / elapsed_sec, 2)
            gpu_alloc_mb, gpu_peak_mb = _gpu_memory_stats(device)
            current_lr = optimizer.param_groups[0]["lr"]

            should_eval = (
                completed_step % config.training.eval_interval == 0
                or completed_step == max_steps
                or (max_tokens is not None and tokens_processed >= max_tokens)
            )
            if should_eval:
                last_val_loss = evaluate_language_loss(
                    model, val_loader, device, tokenizer.pad_id, use_amp, amp_torch_dtype
                )
                gen = generate_text(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=sample_prompt,
                    max_new_tokens=24,
                    temperature=0.8,
                    top_k=40,
                    top_p=0.9,
                    device=device,
                )
                latest_sample_text = gen.full_text
                generated_samples.append(
                    {
                        "step": completed_step,
                        "tokens_processed": tokens_processed,
                        "prompt": sample_prompt,
                        "sample": gen.full_text,
                    }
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
                        epoch=epoch,
                        batch_in_epoch=batch_in_epoch,
                        tokenizer_path=str(tokenizer_path),
                        extra=dict(state_extra_base),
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
                    "epoch": epoch,
                    "tokens_processed": tokens_processed,
                    "unique_dataset_tokens": unique_dataset_tokens,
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
                    if max_tokens is not None:
                        progress = round(min(100.0, (tokens_processed / max(1, max_tokens)) * 100.0), 1)
                    else:
                        progress = round((completed_step / max(1, max_steps)) * 100.0, 1)
                    snap = DashboardSnapshot(
                        model_name=config.model_name,
                        model_version=config.version,
                        dataset_name=dataset_label,
                        unique_dataset_tokens=unique_dataset_tokens,
                        parameter_count=param_count,
                        device=device_str,
                        current_step=completed_step,
                        max_steps=max_steps,
                        epoch=epoch,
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
                        latest_checkpoint=str(best_ckpt_path if best_ckpt_path.exists() else final_ckpt_path),
                        sample_text=latest_sample_text,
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
                    epoch=epoch,
                    batch_in_epoch=batch_in_epoch,
                    tokenizer_path=str(tokenizer_path),
                    extra=dict(state_extra_base),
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
    finally:
        try:
            signal.signal(signal.SIGINT, previous_sigint)
        except (ValueError, TypeError):
            pass

    final_val_loss = evaluate_language_loss(
        model, val_loader, device, tokenizer.pad_id, use_amp, amp_torch_dtype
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
            epoch=epoch,
            batch_in_epoch=batch_in_epoch,
            tokenizer_path=str(tokenizer_path),
            extra=dict(state_extra_base),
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
        epoch=epoch,
        batch_in_epoch=batch_in_epoch,
        tokenizer_path=str(tokenizer_path),
        extra={
            **state_extra_base,
            "stopped_reason": stopped_reason,
            "interrupted": interrupted,
            "oom_recoveries": oom_recoveries,
            "oom_events": oom_events,
        },
    )

    total_elapsed = max(1e-6, time.perf_counter() - t0)
    avg_tok_per_sec = round((tokens_processed - start_tokens) / total_elapsed, 2)
    gpu_alloc_mb, peak_mem_mb = _gpu_memory_stats(device)
    final_ppl = round(compute_perplexity(final_val_loss), 4)
    progress_final = (
        round(min(100.0, (tokens_processed / max(1, max_tokens)) * 100.0), 1)
        if max_tokens is not None
        else round((completed_step / max(1, max_steps)) * 100.0, 1)
    )

    final_snapshot = DashboardSnapshot(
        model_name=config.model_name,
        model_version=config.version,
        dataset_name=dataset_label,
        unique_dataset_tokens=unique_dataset_tokens,
        parameter_count=param_count,
        device=device_str,
        current_step=completed_step,
        max_steps=max_steps,
        epoch=epoch,
        progress_pct=progress_final,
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
        latest_checkpoint=str(final_ckpt_path),
        sample_text=latest_sample_text,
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
            "overflow_skips": overflow_skips,
            "oom_recoveries": oom_recoveries,
            "oom_events": oom_events,
            "active_micro_batch_size": active_micro_batch,
            "active_grad_accumulation_steps": active_grad_accum,
            "effective_batch_size": loader_micro_batch * loader_grad_accum,
            "gradient_checkpointing": active_grad_ckpt,
            "amp_dtype": amp_label,
            "generated_samples": generated_samples,
            "dataset_stats": ds_stats,
        },
    )

    return LanguageTrainingResult(
        steps_completed=completed_step,
        epochs_completed=epoch,
        unique_dataset_tokens=unique_dataset_tokens,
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
        overflow_skips=overflow_skips,
        checkpoint_path=str(final_ckpt_path),
        best_checkpoint_path=str(best_ckpt_path),
        metrics_json_path=str(metrics_json_path),
        metrics_csv_path=str(metrics_csv_path),
        dataset_stats=ds_stats,
        elapsed_seconds=round(total_elapsed, 3),
        stopped_reason=stopped_reason,
        early_stopped=early_stopped,
        interrupted=interrupted,
        oom_recoveries=oom_recoveries,
        active_micro_batch_size=active_micro_batch,
        active_grad_accumulation_steps=active_grad_accum,
        effective_batch_size=loader_micro_batch * loader_grad_accum,
        gradient_checkpointing=active_grad_ckpt,
        amp_dtype=amp_label,
        oom_events=oom_events,
        generated_samples=generated_samples,
        history=history,
    )
