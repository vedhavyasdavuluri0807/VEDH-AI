"""Reproducible offline language evaluation suite for VEDH-AI."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from training.binary_dataset import MemoryMappedTokenDataset
from training.dataset import LanguageModelingDataset, build_language_datasets, load_documents_from_path
from training.train_language import compute_perplexity, evaluate_language_loss, load_checkpoint
from vedh.config import VEDHConfig, detect_hardware, resolve_device_and_precision
from vedh.generation import generate_text
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer


EVALUATION_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "sc_1",
        "category": "sentence_completion",
        "prompt": "When the local model finishes loading its weights, it begins",
    },
    {
        "id": "sc_2",
        "category": "sentence_completion",
        "prompt": "Careful validation ensures that training progress is measured",
    },
    {
        "id": "gr_1",
        "category": "basic_grammar",
        "prompt": "She walked into the quiet library and",
    },
    {
        "id": "gr_2",
        "category": "basic_grammar",
        "prompt": "Although the morning was cold, the engineers",
    },
    {
        "id": "st_1",
        "category": "short_story",
        "prompt": "Once upon a time, a small silver lantern sat beside the harbor.",
    },
    {
        "id": "st_2",
        "category": "short_story",
        "prompt": "Maya opened the dusty notebook and found a map drawn in blue ink.",
    },
    {
        "id": "fq_1",
        "category": "simple_factual",
        "prompt": "Question: How many hours are in one day? Answer:",
    },
    {
        "id": "fq_2",
        "category": "simple_factual",
        "prompt": "Question: What freezes into ice when cooled below zero degrees Celsius? Answer:",
    },
]


def compute_repetition_and_diversity(token_sequences: Sequence[Sequence[int]]) -> Dict[str, float]:
    """Compute distinct-1, distinct-2, repeated 3-gram rate, and max consecutive repeat."""
    all_unigrams: List[int] = []
    all_bigrams: List[Tuple[int, int]] = []
    all_trigrams: List[Tuple[int, int, int]] = []
    max_consecutive = 0

    for seq in token_sequences:
        if not seq:
            continue
        all_unigrams.extend(seq)
        run = 1
        for i in range(1, len(seq)):
            if seq[i] == seq[i - 1]:
                run += 1
            else:
                run = 1
            if run > max_consecutive:
                max_consecutive = run
            all_bigrams.append((seq[i - 1], seq[i]))
        for i in range(2, len(seq)):
            all_trigrams.append((seq[i - 2], seq[i - 1], seq[i]))

    n1 = len(all_unigrams)
    n2 = len(all_bigrams)
    n3 = len(all_trigrams)

    distinct_1 = len(set(all_unigrams)) / max(1, n1)
    distinct_2 = len(set(all_bigrams)) / max(1, n2)
    tri_counts = Counter(all_trigrams)
    repeated_trigrams = sum(c - 1 for c in tri_counts.values() if c > 1)
    repeated_3gram_rate = repeated_trigrams / max(1, n3)

    return {
        "total_generated_tokens": n1,
        "unique_generated_tokens": len(set(all_unigrams)),
        "distinct_1": round(distinct_1, 4),
        "distinct_2": round(distinct_2, 4),
        "repeated_3gram_rate": round(repeated_3gram_rate, 4),
        "max_consecutive_token_repeat": max_consecutive,
    }


def _build_test_loader_if_available(
    dataset_path: str | Path,
    tokenizer: ByteLevelBPETokenizer,
    context_length: int,
    batch_size: int,
) -> Optional[DataLoader]:
    target = Path(dataset_path)
    if not (target.is_file() and target.name == "manifest.json"):
        return None
    manifest = json.loads(target.read_text(encoding="utf-8"))
    bin_splits = manifest.get("binary_splits", {})
    if "test" in bin_splits and Path(bin_splits["test"]["bin_path"]).exists():
        test_ds = MemoryMappedTokenDataset(
            bin_splits["test"]["bin_path"],
            context_length=context_length,
            pad_id=tokenizer.pad_id,
        )
        return DataLoader(test_ds, batch_size=min(batch_size, len(test_ds)), shuffle=False)

    if "test" in manifest.get("splits", {}) and Path(manifest["splits"]["test"]["path"]).exists():
        test_docs = load_documents_from_path(manifest["splits"]["test"]["path"])
        test_ds = LanguageModelingDataset(test_docs, tokenizer, context_length=context_length)
        return DataLoader(test_ds, batch_size=min(batch_size, len(test_ds)), shuffle=False)
    return None


def evaluate_language_suite(
    model: VEDHModel,
    tokenizer: ByteLevelBPETokenizer,
    config: VEDHConfig,
    dataset_path: Optional[str | Path] = None,
    prompts: Optional[Sequence[Dict[str, str]]] = None,
    max_new_tokens: int = 32,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    seed: int = 42,
    device: Optional[str | torch.device] = None,
) -> Dict[str, Any]:
    """Run reproducible language evaluation: val/test perplexity, diversity, repetition, samples."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    hw = detect_hardware()
    device_str, use_amp, batch_size = resolve_device_and_precision(config, hw)
    target_device = torch.device(device) if device is not None else torch.device(device_str)

    prompt_list = list(prompts or EVALUATION_PROMPTS)
    samples: List[Dict[str, Any]] = []
    generated_seqs: List[List[int]] = []

    for item in prompt_list:
        res = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=item["prompt"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            device=target_device,
        )
        generated_seqs.append(res.generated_token_ids)
        samples.append(
            {
                "id": item["id"],
                "category": item["category"],
                "prompt": item["prompt"],
                "generated_text": res.generated_text,
                "generated_tokens": len(res.generated_token_ids),
                "stopped_on_eos": res.stopped_on_eos,
            }
        )

    diversity_metrics = compute_repetition_and_diversity(generated_seqs)

    perplexity_metrics: Dict[str, Any] = {}
    if dataset_path is not None:
        _, val_ds, ds_stats = build_language_datasets(
            dataset_path=dataset_path,
            tokenizer=tokenizer,
            context_length=config.model.context_length,
            val_split=config.training.val_split,
            seed=config.seed,
        )
        val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)
        val_loss = evaluate_language_loss(model, val_loader, target_device, tokenizer.pad_id, use_amp)
        perplexity_metrics["val_loss"] = round(val_loss, 6)
        perplexity_metrics["val_perplexity"] = round(compute_perplexity(val_loss), 4)
        perplexity_metrics["val_sequences"] = ds_stats["val_sequences"]

        test_loader = _build_test_loader_if_available(
            dataset_path, tokenizer, config.model.context_length, batch_size
        )
        if test_loader is not None:
            test_loss = evaluate_language_loss(
                model, test_loader, target_device, tokenizer.pad_id, use_amp
            )
            perplexity_metrics["test_loss"] = round(test_loss, 6)
            perplexity_metrics["test_perplexity"] = round(compute_perplexity(test_loss), 4)

    return {
        "generation_settings": {
            "seed": seed,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
        },
        "perplexity": perplexity_metrics,
        "diversity_and_repetition": diversity_metrics,
        "samples": samples,
    }


def evaluate_checkpoint_language_suite(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    dataset_path: Optional[str | Path] = None,
    output_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load checkpoint + tokenizer and execute the full language evaluation suite."""
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    hw = detect_hardware()
    device = torch.device(hw.recommended_device)
    model, cfg, payload = load_checkpoint(checkpoint_path, device=device)

    report = evaluate_language_suite(
        model=model,
        tokenizer=tokenizer,
        config=cfg,
        dataset_path=dataset_path,
        device=device,
    )
    report["checkpoint"] = str(checkpoint_path)
    report["language_trained"] = bool(payload.get("language_trained", False))
    report["language_steps"] = int(payload.get("language_steps", payload.get("step", 0)))
    report["tokens_processed"] = int(payload.get("tokens_processed", 0))

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

