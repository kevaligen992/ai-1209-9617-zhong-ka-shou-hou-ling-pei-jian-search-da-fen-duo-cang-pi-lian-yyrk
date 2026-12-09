"""Data contracts for deterministic ranking weight accumulation and updates."""

from __future__ import annotations

from dataclasses import dataclass


class WeightAccumError(ValueError):
    """Raised when gradient accumulation or step updates violate invariants."""


@dataclass(frozen=True)
class WeightAccumConfig:
    """Hyperparameters for ranking weight accumulation, clipping, and decay."""

    feature_dim: int = 5
    decimal_precision: int = 50
    base_learning_rate: float = 0.05
    lr_decay_rate: float = 0.02
    grad_clip_l2: float = 2.5
    l2_reg: float = 1e-4
    logit_clamp: float = 40.0

    def validate(self) -> None:
        if self.feature_dim <= 0:
            raise WeightAccumError("feature_dim must be positive")
        if self.decimal_precision < 28:
            raise WeightAccumError("decimal_precision must be >= 28")
        if self.base_learning_rate <= 0.0:
            raise WeightAccumError("base_learning_rate must be positive")
        if self.lr_decay_rate < 0.0:
            raise WeightAccumError("lr_decay_rate must be non-negative")
        if self.grad_clip_l2 <= 0.0:
            raise WeightAccumError("grad_clip_l2 must be positive")
        if self.l2_reg < 0.0:
            raise WeightAccumError("l2_reg must be non-negative")


@dataclass(frozen=True)
class GradientShardDelta:
    """Exact accumulated gradient sum for a depot shard or micro-batch slice."""

    delta_id: str
    depot_id: str
    norm_version: int
    active_samples: int
    padded_samples: int
    grad_sum: tuple[str, ...]
    loss_sum: str
    delta_digest: str


@dataclass(frozen=True)
class WeightStateSnapshot:
    """Versioned ranking model weights and optimizer step state."""

    norm_version: int
    step_index: int
    weights: tuple[float, ...]
    last_learning_rate: float
    last_grad_norm: float
    last_mean_loss: float
    cumulative_active_samples: int
    state_digest: str
