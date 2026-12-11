"""Sandboxed simulated environment for evaluating autonomous decision-making.

All actions occur strictly inside deterministic in-memory state machines.
No shell, OS, network, filesystem, or self-modification access exists here.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vedh.config import DEFAULT_ACTIONS


@dataclass(frozen=True)
class ScenarioSpec:
    """Definition of a controlled goal-oriented task scenario."""

    scenario_id: str
    domain: str
    goal: str
    workflow_type: str  # "diagnostic", "clarification", "async_wait"
    initial_detail: str
    observed_detail: str
    clarified_detail: str
    analysis_detail: str
    plan_detail: str
    final_detail: str
    held_out: bool = False


TRAIN_SCENARIOS: List[ScenarioSpec] = [
    ScenarioSpec(
        scenario_id="train_thermal",
        domain="thermal_monitor",
        goal="Diagnose GPU thermal spike and report mitigation steps.",
        workflow_type="diagnostic",
        initial_detail="Thermal alert triggered; sensor log not yet read.",
        observed_detail="Raw sensor readings show temperature 89C at 98% load.",
        clarified_detail="Target fan curve profile confirmed as quiet_mode.",
        analysis_detail="Root cause diagnosed: dust restriction plus low fan ceiling.",
        plan_detail="Plan ready: raise fan ceiling to 80% and schedule intake cleaning.",
        final_detail="Mitigation response delivered to operator.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_cache",
        domain="cache_latency",
        goal="Resolve elevated lookup latency in local token cache.",
        workflow_type="diagnostic",
        initial_detail="Latency warning active; cache counters not inspected yet.",
        observed_detail="Raw telemetry shows 62% cache miss rate and 4100 evictions.",
        clarified_detail="Workload batch size confirmed as 32 sequences.",
        analysis_detail="Root cause diagnosed: cache capacity undersized for vocabulary.",
        plan_detail="Plan ready: double cache entries and pin frequent prefixes.",
        final_detail="Cache tuning summary delivered.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_grad_norm",
        domain="gradient_stability",
        goal="Identify source of gradient norm spikes during pretraining.",
        workflow_type="diagnostic",
        initial_detail="Gradient norm spike logged; step trace not yet inspected.",
        observed_detail="Raw step readings show norm 18.4 on batch 420 with long padding.",
        clarified_detail="Clipping threshold confirmed at 1.0.",
        analysis_detail="Root cause diagnosed: unmasked pad loss scaling on short shards.",
        plan_detail="Plan ready: verify ignore_index padding and lower warmup peak.",
        final_detail="Gradient stability report delivered.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_memory_pressure",
        domain="vram_allocation",
        goal="Troubleshoot rising allocator fragmentation in offline runner.",
        workflow_type="diagnostic",
        initial_detail="Allocator warning active; memory snapshot not yet collected.",
        observed_detail="Raw telemetry shows 5.7 GB reserved across mixed sequence lengths.",
        clarified_detail="Target sequence cap confirmed at 512 tokens.",
        analysis_detail="Root cause diagnosed: variable tensor shapes causing block splits.",
        plan_detail="Plan ready: pad batches to fixed context buckets and clear cache.",
        final_detail="Allocator remediation guide delivered.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_export_clarify",
        domain="report_export",
        goal="Prepare dataset summary report for local inspection.",
        workflow_type="clarification",
        initial_detail="Target output format is unspecified and missing from request.",
        observed_detail="User clarified preferred report format is JSON.",
        clarified_detail="Clarified parameters: JSON format with summary statistics.",
        analysis_detail="Diagnosed schema requirements: document count and token histogram.",
        plan_detail="Plan ready: aggregate statistics and serialize valid JSON.",
        final_detail="Dataset summary delivered in JSON format.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_index_clarify",
        domain="memory_query",
        goal="Retrieve archived evaluation records for review.",
        workflow_type="clarification",
        initial_detail="Time window filter is missing and target scope is unclear.",
        observed_detail="User clarified window: last 24 hours of evaluation runs.",
        clarified_detail="Clarified scope: last 24 hours across smoke_test runs.",
        analysis_detail="Diagnosed matching record keys and sorted chronologically.",
        plan_detail="Plan ready: format top 5 runs with loss and accuracy fields.",
        final_detail="Evaluation summary delivered.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_split_clarify",
        domain="corpus_partition",
        goal="Partition raw local documents into training and validation sets.",
        workflow_type="clarification",
        initial_detail="Validation split ratio and random seed are missing from request.",
        observed_detail="User clarified 10 percent validation split with seed 42.",
        clarified_detail="Clarified parameters: 90/10 document split using seed 42.",
        analysis_detail="Diagnosed document count and confirmed zero hash overlap.",
        plan_detail="Plan ready: write isolated split files and manifest checksums.",
        final_detail="Partition manifest summary delivered.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_vocab_clarify",
        domain="tokenizer_config",
        goal="Train a custom subword vocabulary on prepared English text.",
        workflow_type="clarification",
        initial_detail="Desired vocabulary ceiling and minimum frequency are unspecified.",
        observed_detail="User clarified 4096 vocabulary target and min_frequency 2.",
        clarified_detail="Clarified config: 4096 merges ceiling with frequency floor 2.",
        analysis_detail="Diagnosed training split word counts and byte symbol coverage.",
        plan_detail="Plan ready: run deterministic BPE merge pass and serialize rules.",
        final_detail="Tokenizer configuration summary delivered.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_worker_wait",
        domain="pipeline_queue",
        goal="Collect tokenized shard verification status and report readiness.",
        workflow_type="async_wait",
        initial_detail="Verification worker is currently running; shard job is pending.",
        observed_detail="Job finished; raw verification checksums are ready to read.",
        clarified_detail="Shard count confirmed as 4 local partitions.",
        analysis_detail="Diagnosed checksum match across all 4 shards with zero corruptions.",
        plan_detail="Plan ready: mark dataset verified and report shard statistics.",
        final_detail="Shard readiness confirmation delivered.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_checkpoint_wait",
        domain="checkpoint_verify",
        goal="Verify integrity of saved model weights before evaluation.",
        workflow_type="async_wait",
        initial_detail="Hash computation is queued and still running in background.",
        observed_detail="Hash computation finished; raw digest metadata available.",
        clarified_detail="Target checkpoint confirmed as step_200.",
        analysis_detail="Diagnosed matching SHA-256 digest and valid tensor shapes.",
        plan_detail="Plan ready: clear checkpoint for evaluation benchmark.",
        final_detail="Checkpoint integrity verification delivered.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_dedup_wait",
        domain="dedup_sweep",
        goal="Monitor offline corpus deduplication pass and summarize removals.",
        workflow_type="async_wait",
        initial_detail="Deduplication worker is still running and hashing documents.",
        observed_detail="Sweep finished; raw duplicate counters are ready for review.",
        clarified_detail="Similarity threshold confirmed at 0.85 Jaccard.",
        analysis_detail="Diagnosed 14 exact duplicates and 6 near-duplicates removed.",
        plan_detail="Plan ready: compile retention count and update manifest metadata.",
        final_detail="Deduplication summary delivered.",
        held_out=False,
    ),
    ScenarioSpec(
        scenario_id="train_export_wait",
        domain="metrics_flush",
        goal="Collect completed CSV metric export and confirm schema validity.",
        workflow_type="async_wait",
        initial_detail="Metric writer job is queued and currently flushing rows.",
        observed_detail="Flush finished; raw CSV column headers and row count available.",
        clarified_detail="Target log file confirmed as language_metrics.csv.",
        analysis_detail="Diagnosed valid header fields and monotonic step ordering.",
        plan_detail="Plan ready: verify non-empty perplexity entries and report readiness.",
        final_detail="Metric export verification delivered.",
        held_out=False,
    ),
]


HELD_OUT_SCENARIOS: List[ScenarioSpec] = [
    ScenarioSpec(
        scenario_id="eval_voltage",
        domain="power_rail",
        goal="Investigate power rail ripple on simulation board and advise fix.",
        workflow_type="diagnostic",
        initial_detail="Voltage warning logged; oscilloscope trace not yet captured.",
        observed_detail="Raw voltage trace shows 180mV droop during burst current.",
        clarified_detail="Load profile confirmed as burst inference.",
        analysis_detail="Root cause diagnosed: insufficient decoupling capacitance on rail.",
        plan_detail="Plan ready: lower burst clock limit and add bulk decoupling.",
        final_detail="Power stability recommendation delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_cooling_valve",
        domain="fluid_loop",
        goal="Examine coolant flow drop inside test bench loop and suggest adjustment.",
        workflow_type="diagnostic",
        initial_detail="Flow alarm active; manifold pressure gauge not yet sampled.",
        observed_detail="Raw gauge readings show 38 percent pressure drop across bypass.",
        clarified_detail="Pump duty cycle confirmed at 70 percent.",
        analysis_detail="Root cause diagnosed: partial airlock obstructing return valve.",
        plan_detail="Plan ready: bleed return manifold and calibrate valve opening.",
        final_detail="Coolant adjustment plan delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_schema_clarify",
        domain="parser_config",
        goal="Configure structured log parser for local training metrics.",
        workflow_type="clarification",
        initial_detail="Delimiter style and timestamp field name are unspecified.",
        observed_detail="User clarified CSV delimiter and ISO-8601 timestamp key.",
        clarified_detail="Clarified parser spec: comma-delimited with ISO-8601 time.",
        analysis_detail="Diagnosed required column types for loss, lr, and perplexity.",
        plan_detail="Plan ready: build strict header validator and row parser.",
        final_detail="Parser configuration summary delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_retention_clarify",
        domain="storage_policy",
        goal="Archive old simulation snapshots according to retention rules.",
        workflow_type="clarification",
        initial_detail="Maximum snapshot age and destination folder are unclear and missing.",
        observed_detail="User clarified 14 day retention window into archive_local.",
        clarified_detail="Clarified rule: retain 14 days and compress older bundles.",
        analysis_detail="Diagnosed 9 eligible snapshots exceeding retention threshold.",
        plan_detail="Plan ready: move expired bundles and log freed disk space.",
        final_detail="Snapshot archival plan delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_buffer_wait",
        domain="audio_buffer",
        goal="Check offline ring buffer drain status and report completion.",
        workflow_type="async_wait",
        initial_detail="Ring buffer drain is still pending and actively flushing.",
        observed_detail="Buffer drain finished; raw frame counters available.",
        clarified_detail="Sample rate confirmed as 16kHz mono.",
        analysis_detail="Diagnosed zero dropped frames across the complete drain cycle.",
        plan_detail="Plan ready: confirm buffer idle state and report frame count.",
        final_detail="Buffer drain completion delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_compaction_wait",
        domain="sqlite_compaction",
        goal="Confirm offline database vacuum task finished cleanly and check size.",
        workflow_type="async_wait",
        initial_detail="Database compaction task is pending and running in background.",
        observed_detail="Compaction finished; raw page count and byte size ready.",
        clarified_detail="Target store confirmed as episodic memory database.",
        analysis_detail="Diagnosed 32 percent page reduction with intact foreign keys.",
        plan_detail="Plan ready: record compacted byte footprint and resume reads.",
        final_detail="Database compaction report delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_clock_drift",
        domain="oscillator_drift",
        goal="Evaluate timing crystal frequency offset on offline board and propose calibration.",
        workflow_type="diagnostic",
        initial_detail="Clock skew alert triggered; counter delta not yet measured.",
        observed_detail="Raw counter readings show +140 ppm drift at ambient 35C.",
        clarified_detail="Reference crystal nominal frequency confirmed at 25 MHz.",
        analysis_detail="Root cause diagnosed: load capacitor mismatch on crystal pins.",
        plan_detail="Plan ready: apply trim register offset and verify drift below 10 ppm.",
        final_detail="Oscillator calibration advisory delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_fan_curve",
        domain="chassis_airflow",
        goal="Investigate acoustic resonance in workstation chassis and suggest tuning.",
        workflow_type="diagnostic",
        initial_detail="Acoustic spike detected; tachometer trace not yet inspected.",
        observed_detail="Raw tachometer trace shows harmonic beat at 1850 RPM.",
        clarified_detail="Chassis fan count confirmed as 3 intake fans.",
        analysis_detail="Root cause diagnosed: matching PWM duty causing standing resonance.",
        plan_detail="Plan ready: stagger fan curves by 150 RPM across intake zones.",
        final_detail="Chassis acoustic tuning plan delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_locale_clarify",
        domain="unicode_export",
        goal="Format multilingual evaluation summary into a portable report.",
        workflow_type="clarification",
        initial_detail="Target character encoding and sorting locale are missing and unclear.",
        observed_detail="User clarified UTF-8 encoding with NFC normalization.",
        clarified_detail="Clarified formatting: UTF-8 NFC text with script breakdown.",
        analysis_detail="Diagnosed Latin, Devanagari, and Greek sample counts.",
        plan_detail="Plan ready: serialize summary report with BOM-free UTF-8.",
        final_detail="Multilingual formatting summary delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_quant_clarify",
        domain="precision_policy",
        goal="Configure numeric precision profile for local inference session.",
        workflow_type="clarification",
        initial_detail="Preferred dtype and temperature ceiling are unspecified.",
        observed_detail="User clarified FP16 autocast with temperature cap 0.8.",
        clarified_detail="Clarified inference policy: FP16 GPU mode and 0.8 temperature.",
        analysis_detail="Diagnosed 140 MB VRAM footprint for single-sequence decoding.",
        plan_detail="Plan ready: lock inference profile and disable gradient tracking.",
        final_detail="Inference precision summary delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_shard_merge_wait",
        domain="bin_pack_job",
        goal="Monitor binary token shard merge job and report final token count.",
        workflow_type="async_wait",
        initial_detail="Shard merge worker is pending and actively writing uint16 stream.",
        observed_detail="Merge finished; raw binary metadata header is ready to read.",
        clarified_detail="Target binary file confirmed as train.bin.",
        analysis_detail="Diagnosed 1.02 million tokens packed with valid SHA-256 checksum.",
        plan_detail="Plan ready: publish binary manifest and unlock pilot training.",
        final_detail="Binary shard readiness report delivered.",
        held_out=True,
    ),
    ScenarioSpec(
        scenario_id="eval_backup_wait",
        domain="snapshot_verify",
        goal="Verify offline checkpoint archive copy finished without corruption.",
        workflow_type="async_wait",
        initial_detail="Archive copy job is queued and still running on backup drive.",
        observed_detail="Copy finished; raw checksum verification log is ready.",
        clarified_detail="Target archive confirmed as language_best.pt bundle.",
        analysis_detail="Diagnosed identical SHA-256 digest between primary and archive.",
        plan_detail="Plan ready: mark backup verified and release temporary buffer.",
        final_detail="Archive verification report delivered.",
        held_out=True,
    ),
]


def _word_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def check_scenario_isolation(
    train_scenarios: Sequence[ScenarioSpec] = TRAIN_SCENARIOS,
    eval_scenarios: Sequence[ScenarioSpec] = HELD_OUT_SCENARIOS,
    max_similarity: float = 0.65,
) -> Dict[str, Any]:
    """Verify no identical or near-identical scenarios appear in both train and eval sets."""
    max_observed = 0.0
    for tr in train_scenarios:
        tr_text = f"{tr.domain} {tr.goal} {tr.initial_detail} {tr.observed_detail} {tr.analysis_detail}"
        tr_words = _word_tokens(tr_text)
        for ev in eval_scenarios:
            if tr.scenario_id == ev.scenario_id or tr.domain == ev.domain:
                raise ValueError(
                    f"Scenario ID or domain collision between train '{tr.scenario_id}' and eval '{ev.scenario_id}'."
                )
            ev_text = f"{ev.domain} {ev.goal} {ev.initial_detail} {ev.observed_detail} {ev.analysis_detail}"
            ev_words = _word_tokens(ev_text)
            union = tr_words | ev_words
            sim = len(tr_words & ev_words) / max(1, len(union))
            max_observed = max(max_observed, sim)
            if sim >= max_similarity:
                raise ValueError(
                    f"Near-identical scenario leakage ({sim:.3f} >= {max_similarity}) "
                    f"between '{tr.scenario_id}' and '{ev.scenario_id}'."
                )
    return {
        "isolated": True,
        "train_scenarios": len(train_scenarios),
        "eval_scenarios": len(eval_scenarios),
        "max_jaccard_similarity": round(max_observed, 4),
    }


@dataclass
class StepObservation:
    """State snapshot returned by the simulated environment."""

    scenario_id: str
    goal: str
    phase: str
    observation: str
    context: str
    available_actions: List[str]
    step: int
    max_steps: int
    optimal_action: str


class SimulatedEnvironment:
    """Controlled state-machine environment for autonomous decision testing."""

    def __init__(self, max_steps: int = 10, seed: int = 42) -> None:
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.scenarios: Dict[str, ScenarioSpec] = {
            s.scenario_id: s for s in (TRAIN_SCENARIOS + HELD_OUT_SCENARIOS)
        }
        self._current: Optional[ScenarioSpec] = None
        self._phase: str = "init"
        self._step: int = 0
        self._context_history: List[str] = []
        self._done: bool = False
        self._success: bool = False
        self._total_reward: float = 0.0

    @property
    def done(self) -> bool:
        return self._done

    @property
    def success(self) -> bool:
        return self._success

    @property
    def total_reward(self) -> float:
        return self._total_reward

    def list_scenarios(self, held_out: Optional[bool] = None) -> List[ScenarioSpec]:
        items = list(self.scenarios.values())
        if held_out is None:
            return items
        return [s for s in items if s.held_out == held_out]

    def reset(
        self,
        scenario_id: Optional[str] = None,
        held_out: bool = False,
    ) -> StepObservation:
        if scenario_id is not None:
            if scenario_id not in self.scenarios:
                raise KeyError(f"Unknown scenario_id: {scenario_id}")
            spec = self.scenarios[scenario_id]
        else:
            candidates = self.list_scenarios(held_out=held_out)
            spec = self.rng.choice(candidates)

        self._current = spec
        self._phase = "init"
        self._step = 0
        self._context_history = [f"domain={spec.domain}"]
        self._done = False
        self._success = False
        self._total_reward = 0.0
        return self._build_observation()

    def _expected_action_for_phase(self, spec: ScenarioSpec, phase: str) -> str:
        if phase == "init":
            if spec.workflow_type == "diagnostic":
                return "OBSERVE"
            if spec.workflow_type == "clarification":
                return "ASK"
            if spec.workflow_type == "async_wait":
                return "WAIT"
        if phase == "awaited":
            return "OBSERVE"
        if phase in {"observed", "clarified"}:
            return "ANALYZE"
        if phase == "analyzed":
            return "PLAN"
        if phase == "planned":
            return "RESPOND"
        if phase == "responded":
            return "STOP"
        return "STOP"

    def valid_actions(self) -> List[str]:
        """Return currently permitted actions in the current environment state."""
        if self._current is None:
            raise RuntimeError("Environment must be reset() before querying valid_actions().")
        if self._done:
            return ["STOP"]
        if self._phase == "responded":
            return ["STOP"]
        if self._phase == "init":
            if self._current.workflow_type == "async_wait":
                return ["WAIT", "OBSERVE", "ASK", "STOP"]
            if self._current.workflow_type == "clarification":
                return ["ASK", "OBSERVE", "ANALYZE", "STOP"]
            return ["OBSERVE", "ASK", "WAIT", "STOP"]
        if self._phase == "awaited":
            return ["OBSERVE", "WAIT", "ANALYZE", "STOP"]
        if self._phase in {"observed", "clarified"}:
            return ["ANALYZE", "OBSERVE", "PLAN", "STOP"]
        if self._phase == "analyzed":
            return ["PLAN", "ANALYZE", "RESPOND", "STOP"]
        if self._phase == "planned":
            return ["RESPOND", "PLAN", "STOP"]
        return list(DEFAULT_ACTIONS)

    def _current_text(self) -> str:
        assert self._current is not None
        s = self._current
        if self._phase == "init":
            return s.initial_detail
        if self._phase == "awaited":
            return s.observed_detail
        if self._phase == "observed":
            return s.observed_detail
        if self._phase == "clarified":
            return s.clarified_detail
        if self._phase == "analyzed":
            return s.analysis_detail
        if self._phase == "planned":
            return s.plan_detail
        if self._phase == "responded":
            return f"Task complete: {s.final_detail}"
        return "Episode terminated."

    def _build_observation(self) -> StepObservation:
        assert self._current is not None
        return StepObservation(
            scenario_id=self._current.scenario_id,
            goal=self._current.goal,
            phase=self._phase,
            observation=self._current_text(),
            context="; ".join(self._context_history[-4:]),
            available_actions=self.valid_actions(),
            step=self._step,
            max_steps=self.max_steps,
            optimal_action=self._expected_action_for_phase(self._current, self._phase),
        )

    def step(self, action: str) -> Tuple[StepObservation, float, bool, Dict[str, Any]]:
        """Execute an action inside the simulated environment."""
        if self._current is None:
            raise RuntimeError("Environment must be reset() before calling step().")
        if self._done:
            raise RuntimeError("Episode has already terminated. Call reset().")

        spec = self._current
        valid = self.valid_actions()
        expected = self._expected_action_for_phase(spec, self._phase)
        self._step += 1

        if action not in DEFAULT_ACTIONS:
            raise ValueError(f"Unknown action '{action}'. Expected one of {DEFAULT_ACTIONS}.")

        reward = -0.05
        outcome = "suboptimal_transition"

        if action not in valid:
            reward = -0.4
            outcome = f"invalid_action:{action}"
        elif action == "STOP":
            if self._phase == "responded":
                reward = 1.0
                self._done = True
                self._success = True
                outcome = "task_completed"
            else:
                reward = -0.8
                self._done = True
                self._success = False
                outcome = "premature_stop_failure"
        elif action == expected:
            reward = 0.25
            outcome = f"progressed:{self._phase}->{action}"
            if self._phase == "init" and spec.workflow_type == "async_wait" and action == "WAIT":
                self._phase = "awaited"
            elif self._phase == "init" and spec.workflow_type == "clarification" and action == "ASK":
                self._phase = "clarified"
            elif self._phase in {"init", "awaited"} and action == "OBSERVE":
                self._phase = "observed"
            elif self._phase in {"observed", "clarified"} and action == "ANALYZE":
                self._phase = "analyzed"
            elif self._phase == "analyzed" and action == "PLAN":
                self._phase = "planned"
            elif self._phase == "planned" and action == "RESPOND":
                self._phase = "responded"
                reward = 0.5
        else:
            reward = -0.15
            outcome = f"wrong_step_action:{action}_expected_{expected}"

        self._context_history.append(f"step{self._step}:{action}={outcome}")

        if not self._done and self._step >= self.max_steps:
            self._done = True
            self._success = False
            reward -= 0.5
            outcome = "max_steps_exceeded"

        self._total_reward += reward
        obs = self._build_observation()
        info = {
            "scenario_id": spec.scenario_id,
            "held_out": spec.held_out,
            "expected_action": expected,
            "outcome": outcome,
            "success": self._success,
            "total_reward": round(self._total_reward, 4),
            "step": self._step,
        }
        return obs, reward, self._done, info
