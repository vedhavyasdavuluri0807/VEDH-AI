"""Configuration management and hardware auto-detection for VEDH-AI."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_ACTIONS: List[str] = [
    "OBSERVE",
    "ANALYZE",
    "PLAN",
    "RESPOND",
    "ASK",
    "WAIT",
    "STOP",
]


@dataclass
class ModelConfig:
    """Architecture hyperparameters for the VEDH decoder-only Transformer."""

    vocab_size: int = 4096
    embed_dim: int = 256
    num_layers: int = 8
    num_heads: int = 8
    context_length: int = 512
    ffn_dim: int = 1024
    dropout: float = 0.1
    activation: str = "gelu"
    tie_weights: bool = True
    bias: bool = False
    init_std: float = 0.02

    def validate(self) -> None:
        if self.vocab_size <= 4:
            raise ValueError(f"vocab_size must be > 4, got {self.vocab_size}")
        if self.embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {self.embed_dim}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.context_length <= 0:
            raise ValueError(f"context_length must be positive, got {self.context_length}")
        if self.ffn_dim <= 0:
            raise ValueError(f"ffn_dim must be positive, got {self.ffn_dim}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.activation.lower() not in {"gelu", "relu", "silu"}:
            raise ValueError(f"Unsupported activation: {self.activation}")


@dataclass
class TokenizerConfig:
    """Configuration for the custom byte-level BPE tokenizer."""

    vocab_size: int = 4096
    pad_token: str = "<|pad|>"
    bos_token: str = "<|bos|>"
    eos_token: str = "<|eos|>"
    unk_token: str = "<|unk|>"
    min_frequency: int = 2

    @property
    def special_tokens(self) -> List[str]:
        return [self.pad_token, self.bos_token, self.eos_token, self.unk_token]


@dataclass
class TrainingConfig:
    """Training hyperparameters and runtime paths."""

    batch_size: int = 16
    gradient_accumulation_steps: int = 2
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 100
    max_steps: int = 2000
    max_tokens: Optional[int] = None
    max_duration_seconds: Optional[float] = None
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 1e-4
    eval_interval: int = 100
    save_interval: int = 250
    log_interval: int = 20
    val_split: float = 0.1
    mixed_precision: bool = True
    amp_dtype: str = "fp16"
    gradient_checkpointing: bool = False
    device: str = "auto"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"


@dataclass
class DecisionConfig:
    """Configuration for the trainable decision-making head and episodes."""

    actions: List[str] = field(default_factory=lambda: list(DEFAULT_ACTIONS))
    hidden_dim: int = 256
    dropout: float = 0.1
    max_steps_per_episode: int = 12
    learning_rate: float = 5e-4
    backbone_mode: str = "frozen"  # "frozen", "joint", or "reduced_lr"
    backbone_lr_scale: float = 0.1
    epochs: int = 30
    batch_size: int = 32
    freeze_backbone: bool = True


@dataclass
class MemoryConfig:
    """Configuration for SQLite persistent episodic memory."""

    db_path: str = "logs/vedh_memory.sqlite"
    max_records: int = 10000


@dataclass
class VEDHConfig:
    """Top-level configuration container for VEDH-AI."""

    model_name: str = "VEDH-7.5M"
    version: str = "0.2.0"
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)

    def validate(self) -> None:
        self.model.validate()
        if self.model.vocab_size != self.tokenizer.vocab_size:
            raise ValueError(
                f"model.vocab_size ({self.model.vocab_size}) must match "
                f"tokenizer.vocab_size ({self.tokenizer.vocab_size})"
            )
        if self.training.batch_size <= 0:
            raise ValueError("training.batch_size must be positive")
        if self.training.gradient_accumulation_steps <= 0:
            raise ValueError("training.gradient_accumulation_steps must be positive")
        if self.training.amp_dtype.lower() not in {"fp16", "bf16", "fp32"}:
            raise ValueError(
                f"training.amp_dtype must be 'fp16', 'bf16', or 'fp32', got {self.training.amp_dtype}"
            )
        if not 0.0 < self.training.val_split < 1.0:
            raise ValueError("training.val_split must be strictly between 0 and 1")
        if len(self.decision.actions) < 2:
            raise ValueError("decision.actions must contain at least 2 actions")
        if self.decision.backbone_mode not in {"frozen", "joint", "reduced_lr"}:
            raise ValueError(
                f"decision.backbone_mode must be 'frozen', 'joint', or 'reduced_lr', got {self.decision.backbone_mode}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VEDHConfig":
        # Preserve backwards compatibility with Phase 1 checkpoints/configs
        dec_raw = dict(data.get("decision", {}))
        if "backbone_mode" not in dec_raw and "freeze_backbone" in dec_raw:
            dec_raw["backbone_mode"] = "frozen" if dec_raw["freeze_backbone"] else "joint"

        cfg = cls(
            model_name=data.get("model_name", "VEDH-7.5M"),
            version=data.get("version", "0.2.0"),
            seed=int(data.get("seed", 42)),
            model=ModelConfig(**data.get("model", {})),
            tokenizer=TokenizerConfig(**data.get("tokenizer", {})),
            training=TrainingConfig(**data.get("training", {})),
            decision=DecisionConfig(**dec_raw),
            memory=MemoryConfig(**data.get("memory", {})),
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_json(cls, path: str | Path) -> "VEDHConfig":
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def to_json(self, path: str | Path) -> None:
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


@dataclass
class HardwareProfile:
    """Detected local hardware and PyTorch/CUDA capabilities."""

    os_name: str
    os_version: str
    python_version: str
    cpu_name: str
    cpu_logical_cores: int
    ram_total_gb: float
    disk_free_gb: float
    torch_version: str
    cuda_available: bool
    cuda_version: Optional[str]
    gpu_name: Optional[str]
    gpu_vram_gb: Optional[float]
    recommended_device: str
    recommended_mixed_precision: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _get_total_ram_gb() -> float:
    """Query total physical system memory in GiB across Windows/POSIX."""
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / (1024 ** 3), 2)
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024 ** 2), 2)
    except OSError:
        pass
    return 0.0


def detect_hardware(workspace_path: str | Path = ".") -> HardwareProfile:
    """Inspect local CPU, RAM, disk, PyTorch, and CUDA GPU hardware."""
    import torch

    usage = shutil.disk_usage(workspace_path)
    disk_free_gb = round(usage.free / (1024 ** 3), 2)
    cuda_available = bool(torch.cuda.is_available())
    gpu_name: Optional[str] = None
    gpu_vram_gb: Optional[float] = None
    cuda_version: Optional[str] = torch.version.cuda

    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_vram_gb = round(props.total_memory / (1024 ** 3), 2)

    recommended_device = "cuda" if cuda_available else "cpu"
    recommended_mixed_precision = bool(cuda_available)

    return HardwareProfile(
        os_name=platform.system(),
        os_version=platform.version(),
        python_version=platform.python_version(),
        cpu_name=platform.processor() or "Unknown CPU",
        cpu_logical_cores=os.cpu_count() or 1,
        ram_total_gb=_get_total_ram_gb(),
        disk_free_gb=disk_free_gb,
        torch_version=torch.__version__,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        recommended_device=recommended_device,
        recommended_mixed_precision=recommended_mixed_precision,
    )


def resolve_device_and_precision(
    config: VEDHConfig,
    hardware: Optional[HardwareProfile] = None,
) -> tuple[str, bool, int]:
    """Adjust runtime device, mixed precision, and safe batch size for detected hardware."""
    hw = hardware or detect_hardware()
    requested = config.training.device.lower()
    if requested == "auto":
        device = hw.recommended_device
    elif requested.startswith("cuda") and not hw.cuda_available:
        device = "cpu"
    else:
        device = requested

    mixed_precision = bool(config.training.mixed_precision and device.startswith("cuda"))
    batch_size = config.training.batch_size

    if device.startswith("cuda") and hw.gpu_vram_gb is not None:
        if hw.gpu_vram_gb < 4.5 and batch_size > 8:
            batch_size = 8
        elif hw.gpu_vram_gb <= 6.5 and config.model.context_length >= 512 and batch_size > 16:
            batch_size = 16
    elif device == "cpu" and batch_size > 8 and config.model.embed_dim >= 256:
        batch_size = 4

    return device, mixed_precision, batch_size
