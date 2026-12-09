"""Data contracts for multi-mode numerical parity and memory linearity probes."""

from __future__ import annotations

from dataclasses import dataclass


class ParityProbeError(RuntimeError):
    """Raised when parity verification detects numerical drift beyond tolerance."""


@dataclass(frozen=True)
class ParityProbeConfig:
    """Tolerances and probe bounds for parity and memory growth verification."""

    parity_tolerance: float = 1e-11
    micro_batch_size: int = 7
    shuffle_seed: int = 202611
    max_bytes_per_item: float = 16384.0

    def validate(self) -> None:
        if self.parity_tolerance <= 0.0:
            raise ParityProbeError("parity_tolerance must be positive")
        if self.micro_batch_size <= 0:
            raise ParityProbeError("micro_batch_size must be positive")
        if self.max_bytes_per_item <= 0.0:
            raise ParityProbeError("max_bytes_per_item must be positive")


@dataclass(frozen=True)
class ParityCheckResult:
    """Numerical discrepancy report comparing single, micro-batch, full, and shuffled runs."""

    passed: bool
    total_records: int
    active_records: int
    padded_records: int
    max_mean_diff: float
    max_variance_diff: float
    max_weight_diff: float
    retraction_drift: float
    full_batch_digest: str
    micro_batch_digest: str
    single_item_digest: str
    shuffled_depot_digest: str


@dataclass(frozen=True)
class MemoryLinearityPoint:
    """Memory consumption snapshot for one synthetic dataset size."""

    item_count: int
    peak_bytes: int
    current_bytes: int
    elapsed_ms: float
    bytes_per_item: float


@dataclass(frozen=True)
class MemoryLinearityReport:
    """Linearity assessment across multiple dataset scales."""

    passed: bool
    points: tuple[MemoryLinearityPoint, ...]
    growth_slope_ratio: float
    max_bytes_per_item: float
