"""Tests for decision classification, action masking, simulated environment, and SQLite memory."""

from pathlib import Path

import torch

from vedh.config import DecisionConfig, ModelConfig, TokenizerConfig
from vedh.decision import DecisionEngine, DecisionInput
from vedh.environment import SimulatedEnvironment
from vedh.memory import EpisodicMemory
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer


def test_decision_classification_and_action_masking() -> None:
    tok = ByteLevelBPETokenizer(TokenizerConfig(vocab_size=300, min_frequency=1))
    tok.train(["[GOAL] check system [OBS] pending job"])
    mcfg = ModelConfig(
        vocab_size=tok.vocab_size,
        embed_dim=32,
        num_layers=2,
        num_heads=4,
        context_length=32,
        ffn_dim=64,
        dropout=0.0,
    )
    dcfg = DecisionConfig(hidden_dim=32)
    model = VEDHModel(mcfg, dcfg)
    engine = DecisionEngine(model, tok, dcfg, device="cpu")

    allowed = ["OBSERVE", "WAIT"]
    rec = engine.decide(
        DecisionInput(
            goal="Check pending job",
            observation="Job is running",
            available_actions=allowed,
            step=0,
            max_steps=8,
        )
    )
    assert rec.action in allowed
    assert abs(sum(rec.probabilities.values()) - 1.0) < 1e-5
    for act, prob in rec.probabilities.items():
        if act not in allowed:
            assert prob == 0.0

    # Safe termination at max_steps forces STOP
    rec_end = engine.decide(
        DecisionInput(
            goal="Check pending job",
            observation="Job is running",
            available_actions=["OBSERVE", "WAIT", "STOP"],
            step=8,
            max_steps=8,
        )
    )
    assert rec_end.action == "STOP"


def test_simulated_environment_transitions_and_termination() -> None:
    env = SimulatedEnvironment(max_steps=8, seed=7)
    obs = env.reset(scenario_id="eval_voltage")
    assert obs.phase == "init"
    assert not env.done

    # Step through optimal actions to completion
    steps = 0
    while not env.done:
        obs, reward, done, info = env.step(obs.optimal_action)
        steps += 1
        assert isinstance(reward, float)
        assert "outcome" in info

    assert env.done
    assert env.success
    assert env.total_reward > 0.0
    assert steps <= 8

    # Test premature STOP failure
    env.reset(scenario_id="eval_voltage")
    _, reward, done, info = env.step("STOP")
    assert done
    assert not env.success
    assert reward < 0.0
    assert info["outcome"] == "premature_stop_failure"


def test_sqlite_episodic_memory_persistence_and_limit(tmp_path: Path) -> None:
    db_path = tmp_path / "mem.sqlite"
    mem = EpisodicMemory(db_path=db_path, max_records=3)
    assert mem.modifies_weights is False

    mem.start_episode("ep_1", goal="Test goal", scenario_id="eval_voltage")
    for s in range(1, 6):
        mem.record_step(
            episode_id="ep_1",
            step=s,
            goal="Test goal",
            observation=f"Obs {s}",
            action="OBSERVE",
            confidence=0.9,
            outcome="ok",
            reward=0.25,
            done=(s == 5),
        )
    mem.finish_episode("ep_1", success=True, total_reward=1.25, steps_taken=5)

    counts = mem.count_records()
    assert counts["episodes"] == 1
    assert counts["transitions"] == 3  # Enforced max_records=3 pruning

    reopened = EpisodicMemory(db_path=db_path, max_records=3)
    history = reopened.get_episode_history("ep_1")
    assert [h.step for h in history] == [3, 4, 5]
    episodes = reopened.get_episodes()
    assert len(episodes) == 1
    assert episodes[0]["success"] == 1

