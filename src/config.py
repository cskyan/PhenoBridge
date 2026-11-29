"""Explicit, serializable implementation choices (not reported paper hyperparameters)."""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EncoderConfig:
    input_dim: int = 64
    hidden_dim: int = 32
    embedding_dim: int = 64
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1
    negative_slope: float = 0.2
    edge_chunk_size: int = 16384

    def __post_init__(self):
        for name in (
            "input_dim",
            "hidden_dim",
            "embedding_dim",
            "heads",
            "layers",
            "edge_chunk_size",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.dropout < 1 or not 0 < self.negative_slope <= 1:
            raise ValueError("Require 0 <= dropout < 1 and 0 < negative_slope <= 1")


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 0.00001
    margin: float = 0.2
    batch_size: int = 2048
    negatives_per_positive: int = 1
    seed: int = 42
    device: str = "cpu"
    threads: int = 1
    activation: str = "sigmoid"
    checkpoint_every: int = 10

    def __post_init__(self):
        for name in (
            "epochs",
            "batch_size",
            "negatives_per_positive",
            "threads",
            "checkpoint_every",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative and finite")
        if not math.isfinite(self.margin) or self.margin <= 0:
            raise ValueError("margin must be positive and finite")
        if self.activation not in {"sigmoid", "tanh", "identity"}:
            raise ValueError("activation must be sigmoid, tanh, or identity")
        if self.activation == "sigmoid" and self.margin >= 1:
            raise ValueError("sigmoid scores require margin < 1")


@dataclass(frozen=True)
class ScoringConfig:
    alpha: float = 0.5
    max_path_length: int = 3
    relation_weights: dict[str, float] = field(default_factory=dict)
    epsilon: float = 1e-12
    zero_degree: str = "floor_one"
    max_path_expansions: int = 1_000_000
    cache_size: int = 128

    def __post_init__(self):
        if not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be in [0, 1]")
        for name in ("max_path_length", "max_path_expansions", "cache_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be positive and finite")
        if self.zero_degree not in {"floor_one", "zero_weight"}:
            raise ValueError("zero_degree must be floor_one or zero_weight")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in self.relation_weights.values()):
            raise ValueError("relation weights must be finite and in [0, 1]")


@dataclass(frozen=True)
class Config:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)

    @classmethod
    def load(cls, path: str | Path | None = None):
        if path is None:
            return cls()
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(raw) - {"encoder", "training", "scoring"}
        if unknown:
            raise ValueError(f"Unknown config sections: {sorted(unknown)}")
        return cls(
            EncoderConfig(**raw.get("encoder", {})),
            TrainingConfig(**raw.get("training", {})),
            ScoringConfig(**raw.get("scoring", {})),
        )

    def to_dict(self):
        return asdict(self)
