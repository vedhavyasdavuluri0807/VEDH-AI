"""Automated CUDA OOM fault-injection recovery and 50+50 vs 100 step checkpoint equivalence tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from training.train_language import load_checkpoint, train_language_model
from training.train_tokenizer import train_tokenizer_from_config
from vedh.config import VEDHConfig


def _write_synthetic_corpus(path: Path, num_docs: int = 40) -> None:
    docs = [
        (
            f"Synthetic CUDA reliability document {i}: VEDH transforms sequences through "
            f"causal attention, layer normalization, and feed-forward layers cleanly. "
            f"Sample variation token {i * 7 + 3}."
        )
        for i in range(num_docs)
    ]
    path.write_text("\n".join(docs), encoding="utf-8")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_cuda_oom_fault_injection_recovery_and_replay_equivalence(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    _write_synthetic_corpus(corpus, num_docs=32)

    cfg = VEDHConfig.from_json("configs/smoke_test.json")
    cfg.model.dropout = 0.0  # Disable dropout for exact mathematical replay verification
    cfg.training.device = "cuda"
    cfg.training.amp_dtype = "fp32"
    cfg.training.mixed_precision = False
    cfg.training.batch_size = 4
    cfg.training.gradient_accumulation_steps = 1
    cfg.training.eval_interval = 4
    cfg.training.log_interval = 1
    cfg.training.save_interval = 2

    tok_path = tmp_path / "tok.json"
    train_tokenizer_from_config(cfg, corpus, output_path=tok_path)
    cfg.model.vocab_size = cfg.tokenizer.vocab_size

    # Clean baseline on CUDA
    base_cfg = VEDHConfig.from_dict(cfg.to_dict())
    base_cfg.training.checkpoint_dir = str(tmp_path / "base_ckpts")
    base_cfg.training.log_dir = str(tmp_path / "base_logs")
    base_ckpt = tmp_path / "base_ckpts" / "lang.pt"
    base_res = train_language_model(
        config=base_cfg,
        dataset_path=corpus,
        tokenizer_path=tok_path,
        max_steps_override=4,
        output_checkpoint=base_ckpt,
        save_initial=True,
    )

    # Fault-injected run on CUDA: inject OOM at step 2 (mb=4, chunk=0) and mid-accum at step 3 (mb=2, chunk=1)
    oom_cfg = VEDHConfig.from_dict(cfg.to_dict())
    oom_cfg.training.checkpoint_dir = str(tmp_path / "oom_ckpts")
    oom_cfg.training.log_dir = str(tmp_path / "oom_logs")
    oom_ckpt = tmp_path / "oom_ckpts" / "lang.pt"
    fired: set[tuple[int, int, int]] = set()

    def inject(step_num: int, attempt: int, chunk_idx: int, mb: int) -> None:
        key = (step_num, attempt, chunk_idx)
        if step_num == 2 and attempt == 0 and chunk_idx == 0 and key not in fired:
            fired.add(key)
            raise torch.cuda.OutOfMemoryError("Injected OOM at step 2 chunk 0")
        if step_num == 3 and attempt == 0 and chunk_idx == 1 and key not in fired:
            fired.add(key)
            raise torch.cuda.OutOfMemoryError("Injected mid-accumulation OOM at step 3 chunk 1")

    oom_res = train_language_model(
        config=oom_cfg,
        dataset_path=corpus,
        tokenizer_path=tok_path,
        max_steps_override=4,
        output_checkpoint=oom_ckpt,
        save_initial=True,
        oom_fault_injector=inject,
    )

    assert oom_res.oom_recoveries == 2
    assert oom_res.active_micro_batch_size == 1
    assert oom_res.active_grad_accumulation_steps == 4
    assert oom_res.effective_batch_size == 4
    assert oom_res.tokens_processed == base_res.tokens_processed
    assert oom_res.steps_completed == base_res.steps_completed == 4

    base_model, _, base_payload = load_checkpoint(base_ckpt, device="cpu")
    oom_model, _, oom_payload = load_checkpoint(oom_ckpt, device="cpu")
    max_w_diff = max(
        float((p1 - p2).abs().max().item())
        for p1, p2 in zip(base_model.parameters(), oom_model.parameters())
    )
    assert max_w_diff < 1e-5, f"OOM replay weights diverged from baseline by {max_w_diff}"
    assert abs(base_res.final_val_loss - oom_res.final_val_loss) < 1e-5
    assert oom_payload["epoch"] == base_payload["epoch"]
    assert oom_payload["batch_in_epoch"] == base_payload["batch_in_epoch"]

    # Also test automatic fallback to gradient_checkpointing when OOM hits at micro_batch=1
    ckpt_cfg = VEDHConfig.from_dict(cfg.to_dict())
    ckpt_cfg.training.batch_size = 1
    ckpt_cfg.training.gradient_accumulation_steps = 2
    ckpt_cfg.training.checkpoint_dir = str(tmp_path / "gc_ckpts")
    ckpt_cfg.training.log_dir = str(tmp_path / "gc_logs")
    gc_fired = False

    def inject_mb1(step_num: int, attempt: int, chunk_idx: int, mb: int) -> None:
        nonlocal gc_fired
        if step_num == 1 and attempt == 0 and not gc_fired:
            gc_fired = True
            raise torch.cuda.OutOfMemoryError("Injected OOM at micro_batch=1")

    gc_res = train_language_model(
        config=ckpt_cfg,
        dataset_path=corpus,
        tokenizer_path=tok_path,
        max_steps_override=2,
        output_checkpoint=tmp_path / "gc_ckpts" / "lang.pt",
        oom_fault_injector=inject_mb1,
    )
    assert gc_res.oom_recoveries == 1
    assert gc_res.gradient_checkpointing is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_cuda_checkpoint_recovery_50_plus_50_vs_100_steps(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    _write_synthetic_corpus(corpus, num_docs=64)

    cfg = VEDHConfig.from_json("configs/smoke_test.json")
    cfg.training.device = "cuda"
    cfg.training.amp_dtype = "fp16"
    cfg.training.mixed_precision = True
    cfg.training.batch_size = 4
    cfg.training.gradient_accumulation_steps = 2
    cfg.training.eval_interval = 50
    cfg.training.save_interval = 50
    cfg.training.log_interval = 25

    tok_path = tmp_path / "tok.json"
    train_tokenizer_from_config(cfg, corpus, output_path=tok_path)
    cfg.model.vocab_size = cfg.tokenizer.vocab_size

    # Experiment A: 100 uninterrupted steps on CUDA
    cfg_a = VEDHConfig.from_dict(cfg.to_dict())
    cfg_a.training.checkpoint_dir = str(tmp_path / "expA_ckpts")
    cfg_a.training.log_dir = str(tmp_path / "expA_logs")
    ckpt_a = tmp_path / "expA_ckpts" / "lang_a.pt"
    res_a = train_language_model(
        config=cfg_a,
        dataset_path=corpus,
        tokenizer_path=tok_path,
        max_steps_override=100,
        output_checkpoint=ckpt_a,
        save_initial=True,
    )

    # Experiment B Step 1: 50 steps -> save checkpoint
    cfg_b = VEDHConfig.from_dict(cfg.to_dict())
    cfg_b.training.checkpoint_dir = str(tmp_path / "expB_ckpts")
    cfg_b.training.log_dir = str(tmp_path / "expB_logs")
    cfg_b_path = tmp_path / "cfg_b.json"
    cfg_b.to_json(cfg_b_path)
    ckpt_b = tmp_path / "expB_ckpts" / "lang_b.pt"

    res_b1 = train_language_model(
        config=cfg_b,
        dataset_path=corpus,
        tokenizer_path=tok_path,
        max_steps_override=100,
        output_checkpoint=ckpt_b,
        interrupt_after_step=50,
        save_initial=True,
    )
    assert res_b1.steps_completed == 50
    assert res_b1.interrupted is True

    # Experiment B Step 2: Fresh subprocess restart for remaining 50 steps
    runner = f"""
import json
from pathlib import Path
from vedh.config import VEDHConfig
from training.train_language import train_language_model
cfg = VEDHConfig.from_json({str(cfg_b_path)!r})
res = train_language_model(
    config=cfg,
    dataset_path={str(corpus)!r},
    tokenizer_path={str(tok_path)!r},
    resume_from={str(ckpt_b)!r},
    max_steps_override=100,
    output_checkpoint={str(ckpt_b)!r},
    save_initial=False,
)
Path({str(tmp_path / 'res_b2.json')!r}).write_text(json.dumps({{
    'steps_completed': res.steps_completed,
    'tokens_processed': res.tokens_processed,
    'final_train_loss': res.final_train_loss,
    'final_val_loss': res.final_val_loss,
}}), encoding='utf-8')
"""
    subprocess.run(
        [sys.executable, "-c", runner],
        cwd=str(Path(__file__).resolve().parents[1]),
        check=True,
        env=dict(os.environ),
    )
    res_b2 = json.loads((tmp_path / "res_b2.json").read_text(encoding="utf-8"))

    _, _, pay_a = load_checkpoint(ckpt_a, device="cpu")
    _, _, pay_b = load_checkpoint(ckpt_b, device="cpu")

    assert pay_a["step"] == pay_b["step"] == 100
    assert pay_a["tokens_processed"] == pay_b["tokens_processed"] == res_a.tokens_processed == res_b2["tokens_processed"]
    assert pay_a["epoch"] == pay_b["epoch"]
    assert pay_a["batch_in_epoch"] == pay_b["batch_in_epoch"]
    assert pay_a["scheduler_state_dict"] == pay_b["scheduler_state_dict"]
    assert pay_a["scaler_state_dict"] == pay_b["scaler_state_dict"]

    max_param_diff = max(
        float((pay_a["model_state_dict"][k].float() - pay_b["model_state_dict"][k].float()).abs().max().item())
        for k in pay_a["model_state_dict"]
    )
    assert max_param_diff < 1e-5, f"Resumed weights diverged by {max_param_diff}"

    max_exp_avg_diff = max(
        float(
            (
                pay_a["optimizer_state_dict"]["state"][idx]["exp_avg"].float()
                - pay_b["optimizer_state_dict"]["state"][idx]["exp_avg"].float()
            )
            .abs()
            .max()
            .item()
        )
        for idx in pay_a["optimizer_state_dict"]["state"]
    )
    assert pay_a["rng_state"]["python"] == pay_b["rng_state"]["python"]
    assert all(
        torch.equal(ca, cb)
        for ca, cb in zip(pay_a["rng_state"]["cuda"], pay_b["rng_state"]["cuda"])
    )
    assert pay_a["rng_state"]["torch"].shape == pay_b["rng_state"]["torch"].shape
    assert int((pay_a["rng_state"]["torch"] != pay_b["rng_state"]["torch"]).sum().item()) <= 8
    print(
        f"\n[Recovery Parity] max_param_diff={max_param_diff:.6e}, "
        f"max_exp_avg_diff={max_exp_avg_diff:.6e}, "
        f"train_loss_diff={abs(res_a.final_train_loss - res_b2['final_train_loss']):.6e}, "
        f"val_loss_diff={abs(res_a.final_val_loss - res_b2['final_val_loss']):.6e}"
    )
    assert max_exp_avg_diff < 1e-5, f"Optimizer exp_avg diverged by {max_exp_avg_diff}"
    assert abs(res_a.final_train_loss - res_b2["final_train_loss"]) < 1e-5
    assert abs(res_a.final_val_loss - res_b2["final_val_loss"]) < 1e-5
