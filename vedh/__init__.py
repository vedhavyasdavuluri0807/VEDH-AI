"""VEDH-AI Phase 1: Neural Intelligence Foundation."""

from vedh.config import (
    DEFAULT_ACTIONS,
    DecisionConfig,
    HardwareProfile,
    MemoryConfig,
    ModelConfig,
    TokenizerConfig,
    TrainingConfig,
    VEDHConfig,
    detect_hardware,
    resolve_device_and_precision,
)
from vedh.decision import (
    DecisionEngine,
    DecisionInput,
    DecisionRecord,
    RandomDecisionBaseline,
    RuleBasedDecisionBaseline,
)
from vedh.environment import SimulatedEnvironment
from vedh.generation import GenerationResult, generate_text
from vedh.memory import EpisodicMemory
from vedh.model import VEDHModel
from vedh.tokenizer import ByteLevelBPETokenizer

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_ACTIONS",
    "ByteLevelBPETokenizer",
    "DecisionConfig",
    "DecisionEngine",
    "DecisionInput",
    "DecisionRecord",
    "EpisodicMemory",
    "GenerationResult",
    "HardwareProfile",
    "MemoryConfig",
    "ModelConfig",
    "RandomDecisionBaseline",
    "RuleBasedDecisionBaseline",
    "SimulatedEnvironment",
    "TokenizerConfig",
    "TrainingConfig",
    "VEDHConfig",
    "VEDHModel",
    "__version__",
    "detect_hardware",
    "generate_text",
    "resolve_device_and_precision",
]

