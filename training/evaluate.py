"""Independent evaluation suite for language, decision classification, and simulated episodes."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from training.dataset import build_language_datasets
from training.language_eval import evaluate_language_suite
from training.train_decision import (
    build_synthetic_decision_examples,
    evaluate_decision_examples,
)
from training.train_language import compute_perplexity, evaluate_language_loss, load_checkpoint
from vedh.config import VEDHConfig, detect_hardware, resolve_device_and_precision
from vedh.decision import (
    DecisionEngine,
    DecisionInput,
    RandomDecisionBaseline,
    RuleBasedDecisionBaseline,
)
from vedh.environment import HELD_OUT_SCENARIOS, SimulatedEnvironment
from vedh.memory import EpisodicMemory
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer


@dataclass
class SimulationRunSummary:
    """Measured episode outcomes from running inside SimulatedEnvironment."""

    episodes_run: int
    episodes_succeeded: int
    success_rate: float
    average_reward: float
    average_steps: float
    episode_details: List[Dict[str, Any]]


def run_simulated_episodes(
    model: VEDHModel,
    tokenizer: ByteLevelBPETokenizer,
    config: VEDHConfig,
    held_out: bool = True,
    memory: Optional[EpisodicMemory] = None,
    device: Optional[str | torch.device] = None,
) -> SimulationRunSummary:
    """Execute full episodes in SimulatedEnvironment using the learned DecisionEngine."""
    env = SimulatedEnvironment(max_steps=config.decision.max_steps_per_episode, seed=config.seed)
    scenarios = env.list_scenarios(held_out=held_out)
    engine = DecisionEngine(model, tokenizer, config.decision, device=device)

    details: List[Dict[str, Any]] = []
    successes = 0
    total_rewards = 0.0
    total_steps = 0

    for spec in scenarios:
        obs = env.reset(scenario_id=spec.scenario_id)
        engine.reset_history()
        episode_id = f"{spec.scenario_id}_{uuid.uuid4().hex[:8]}"
        if memory is not None:
            memory.start_episode(episode_id, goal=obs.goal, scenario_id=spec.scenario_id)

        done = False
        steps = 0
        while not done:
            din = DecisionInput(
                goal=obs.goal,
                observation=obs.observation,
                context=obs.context,
                available_actions=obs.available_actions,
                step=obs.step,
                max_steps=obs.max_steps,
            )
            record = engine.decide(din, deterministic=True)
            next_obs, reward, done, info = env.step(record.action)
            engine.record_outcome(outcome=info["outcome"], reward=reward)
            steps = info["step"]

            if memory is not None:
                memory.record_step(
                    episode_id=episode_id,
                    step=steps,
                    goal=obs.goal,
                    observation=obs.observation,
                    action=record.action,
                    confidence=record.confidence,
                    outcome=info["outcome"],
                    reward=reward,
                    done=done,
                )
            obs = next_obs

        if memory is not None:
            memory.finish_episode(
                episode_id=episode_id,
                success=env.success,
                total_reward=env.total_reward,
                steps_taken=steps,
            )

        if env.success:
            successes += 1
        total_rewards += env.total_reward
        total_steps += steps
        details.append(
            {
                "episode_id": episode_id,
                "scenario_id": spec.scenario_id,
                "held_out": spec.held_out,
                "success": env.success,
                "steps": steps,
                "total_reward": round(env.total_reward, 4),
            }
        )

    n = max(1, len(scenarios))
    return SimulationRunSummary(
        episodes_run=len(scenarios),
        episodes_succeeded=successes,
        success_rate=round(successes / n, 4),
        average_reward=round(total_rewards / n, 4),
        average_steps=round(total_steps / n, 2),
        episode_details=details,
    )


def run_baseline_episodes(
    config: VEDHConfig,
    held_out: bool = True,
) -> Dict[str, float]:
    """Measure random and rule-based success rates on the same SimulatedEnvironment scenarios."""
    env = SimulatedEnvironment(max_steps=config.decision.max_steps_per_episode, seed=config.seed)
    scenarios = env.list_scenarios(held_out=held_out)
    random_agent = RandomDecisionBaseline(config.decision.actions, seed=config.seed)
    rule_agent = RuleBasedDecisionBaseline(config.decision.actions)

    results: Dict[str, float] = {}
    for label, agent in (("random_success_rate", random_agent), ("rule_success_rate", rule_agent)):
        wins = 0
        for spec in scenarios:
            obs = env.reset(scenario_id=spec.scenario_id)
            done = False
            while not done:
                din = DecisionInput(
                    goal=obs.goal,
                    observation=obs.observation,
                    context=obs.context,
                    available_actions=obs.available_actions,
                    step=obs.step,
                    max_steps=obs.max_steps,
                )
                action = agent.decide(din)
                obs, _, done, _ = env.step(action)
            if env.success:
                wins += 1
        results[label] = round(wins / max(1, len(scenarios)), 4)
    return results


def evaluate_all(
    config: VEDHConfig,
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    dataset_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Run independent language, decision, and simulated environment evaluations."""
    hardware = detect_hardware()
    device_str, use_amp, batch_size = resolve_device_and_precision(config, hardware)
    device = torch.device(device_str)

    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    model, loaded_cfg, payload = load_checkpoint(checkpoint_path, device=device)

    report: Dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "device": device_str,
        "parameter_count": model.count_parameters(trainable_only=True),
        "language_trained": bool(payload.get("language_trained", False)),
        "decision_trained": bool(payload.get("decision_trained", False)),
    }

    if dataset_path is not None:
        _, val_ds, ds_stats = build_language_datasets(
            dataset_path=dataset_path,
            tokenizer=tokenizer,
            context_length=loaded_cfg.model.context_length,
            val_split=loaded_cfg.training.val_split,
            seed=loaded_cfg.seed,
        )
        val_loader = DataLoader(val_ds, batch_size=min(batch_size, len(val_ds)), shuffle=False)
        val_loss = evaluate_language_loss(model, val_loader, device, tokenizer.pad_id, use_amp)
        report["language"] = {
            "val_loss": round(val_loss, 6),
            "perplexity": round(compute_perplexity(val_loss), 4),
            "val_sequences": ds_stats["val_sequences"],
        }
        report["language_suite"] = evaluate_language_suite(
            model=model,
            tokenizer=tokenizer,
            config=loaded_cfg,
            dataset_path=dataset_path,
            device=device,
        )

    held_out_examples = build_synthetic_decision_examples(
        HELD_OUT_SCENARIOS,
        max_steps=loaded_cfg.decision.max_steps_per_episode,
    )
    decision_metrics = evaluate_decision_examples(
        model,
        tokenizer,
        held_out_examples,
        loaded_cfg.decision.actions,
        device,
    )
    sim_summary = run_simulated_episodes(
        model,
        tokenizer,
        loaded_cfg,
        held_out=True,
        memory=None,
        device=device,
    )
    baseline_rates = run_baseline_episodes(loaded_cfg, held_out=True)

    report["decision_held_out"] = decision_metrics
    report["simulation_held_out"] = {
        "episodes_run": sim_summary.episodes_run,
        "episodes_succeeded": sim_summary.episodes_succeeded,
        "success_rate": sim_summary.success_rate,
        "average_reward": sim_summary.average_reward,
        "average_steps": sim_summary.average_steps,
        **baseline_rates,
        "episodes": sim_summary.episode_details,
    }

    log_dir = Path(loaded_cfg.training.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "evaluation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report

