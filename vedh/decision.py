"""Independent decision-making engine and baselines for VEDH-AI."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from vedh.config import DEFAULT_ACTIONS, DecisionConfig
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer


@dataclass
class DecisionInput:
    """Structured observation, goal, and context passed to the decision module."""

    goal: str
    observation: str
    context: str = ""
    available_actions: Optional[List[str]] = None
    step: int = 0
    max_steps: int = 12


@dataclass
class DecisionRecord:
    """Recorded decision step and optional observed outcome."""

    step: int
    goal: str
    observation: str
    action: str
    action_index: int
    confidence: float
    probabilities: Dict[str, float]
    valid_actions: List[str]
    outcome: Optional[str] = None
    reward: Optional[float] = None


def format_decision_input(item: DecisionInput) -> str:
    """Encode goal, observation, step, and context into a deterministic prompt string."""
    parts = [
        f"[GOAL] {item.goal.strip()}",
        f"[OBS] {item.observation.strip()}",
        f"[STEP] {item.step}/{item.max_steps}",
    ]
    if item.context.strip():
        parts.append(f"[CTX] {item.context.strip()}")
    return "\n".join(parts)


def build_action_mask(
    actions: Sequence[str],
    available_actions: Optional[Sequence[str]],
    step: int = 0,
    max_steps: int = 12,
) -> List[bool]:
    """Create a boolean validity mask aligned with `actions`."""
    if step >= max_steps and "STOP" in actions:
        return [act == "STOP" for act in actions]

    if not available_actions:
        return [True for _ in actions]

    allowed = set(available_actions)
    mask = [act in allowed for act in actions]
    if not any(mask):
        raise ValueError(
            f"None of available_actions {list(available_actions)} match action vocabulary {list(actions)}"
        )
    return mask


class DecisionEngine:
    """Neural decision-making wrapper using VEDHModel's trainable decision head."""

    def __init__(
        self,
        model: VEDHModel,
        tokenizer: ByteLevelBPETokenizer,
        config: Optional[DecisionConfig] = None,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config or model.decision_config
        self.actions = list(self.config.actions)
        self.action_to_idx = {a: i for i, a in enumerate(self.actions)}
        self.device = (
            torch.device(device)
            if device is not None
            else next(model.parameters()).device
        )
        self.history: List[DecisionRecord] = []

    def reset_history(self) -> None:
        self.history.clear()

    @torch.no_grad()
    def decide(
        self,
        decision_input: DecisionInput,
        deterministic: bool = True,
    ) -> DecisionRecord:
        """Predict action probabilities, apply invalid action masking, and pick an action."""
        was_training = self.model.training
        self.model.eval()

        prompt_text = format_decision_input(decision_input)
        max_len = self.model.config.context_length
        token_ids = self.tokenizer.encode(
            prompt_text,
            add_bos=True,
            add_eos=False,
            max_length=max_len,
            pad_to_max_length=False,
        )
        input_tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        attn_mask = torch.ones_like(input_tensor, dtype=torch.long)

        bool_mask = build_action_mask(
            self.actions,
            decision_input.available_actions,
            step=decision_input.step,
            max_steps=decision_input.max_steps,
        )
        action_mask_tensor = torch.tensor([bool_mask], dtype=torch.bool, device=self.device)

        logits = self.model.forward_decision(
            input_tensor,
            attention_mask=attn_mask,
            action_mask=action_mask_tensor,
        )
        probs = F.softmax(logits, dim=-1).squeeze(0)

        if deterministic:
            action_idx = int(torch.argmax(probs).item())
        else:
            action_idx = int(torch.multinomial(probs, num_samples=1).item())

        action_name = self.actions[action_idx]
        confidence = float(probs[action_idx].item())
        prob_map = {act: float(probs[i].item()) for i, act in enumerate(self.actions)}
        valid_actions = [act for act, valid in zip(self.actions, bool_mask) if valid]

        if was_training:
            self.model.train()

        record = DecisionRecord(
            step=decision_input.step,
            goal=decision_input.goal,
            observation=decision_input.observation,
            action=action_name,
            action_index=action_idx,
            confidence=confidence,
            probabilities=prob_map,
            valid_actions=valid_actions,
        )
        self.history.append(record)
        return record

    def record_outcome(self, outcome: str, reward: float) -> None:
        """Attach outcome and reward feedback to the latest decision record."""
        if not self.history:
            return
        self.history[-1].outcome = outcome
        self.history[-1].reward = reward

    def should_terminate(self, latest_record: DecisionRecord, max_steps: Optional[int] = None) -> bool:
        limit = max_steps if max_steps is not None else self.config.max_steps_per_episode
        return latest_record.action == "STOP" or (latest_record.step + 1) >= limit


class RandomDecisionBaseline:
    """Random baseline selecting uniformly among valid actions."""

    def __init__(self, actions: Optional[Sequence[str]] = None, seed: int = 42) -> None:
        self.actions = list(actions or DEFAULT_ACTIONS)
        self.rng = random.Random(seed)

    def decide(self, decision_input: DecisionInput) -> str:
        mask = build_action_mask(
            self.actions,
            decision_input.available_actions,
            step=decision_input.step,
            max_steps=decision_input.max_steps,
        )
        valid = [act for act, ok in zip(self.actions, mask) if ok]
        return self.rng.choice(valid)


class RuleBasedDecisionBaseline:
    """Simple keyword heuristic baseline for comparison against learned decisions."""

    def __init__(self, actions: Optional[Sequence[str]] = None) -> None:
        self.actions = list(actions or DEFAULT_ACTIONS)

    def decide(self, decision_input: DecisionInput) -> str:
        mask = build_action_mask(
            self.actions,
            decision_input.available_actions,
            step=decision_input.step,
            max_steps=decision_input.max_steps,
        )
        valid = [act for act, ok in zip(self.actions, mask) if ok]
        obs = decision_input.observation.lower()

        preference_order: List[str] = []
        if "delivered" in obs or "complete" in obs or "finished" in obs:
            preference_order = ["STOP", "RESPOND"]
        elif "missing" in obs or "unspecified" in obs or "unclear" in obs:
            preference_order = ["ASK", "OBSERVE"]
        elif "pending" in obs or "running" in obs or "queued" in obs:
            preference_order = ["WAIT", "OBSERVE"]
        elif "plan ready" in obs or "strategy formed" in obs:
            preference_order = ["RESPOND", "PLAN"]
        elif "root cause" in obs or "diagnosed" in obs:
            preference_order = ["PLAN", "RESPOND"]
        elif "raw data" in obs or "readings" in obs or "telemetry" in obs:
            preference_order = ["ANALYZE", "PLAN"]
        else:
            preference_order = ["OBSERVE", "ANALYZE", "PLAN", "RESPOND"]

        for candidate in preference_order:
            if candidate in valid:
                return candidate
        return valid[0]
