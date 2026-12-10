"""Data contracts for depot click-skew damping and stale version isolation."""

from __future__ import annotations

from dataclasses import dataclass


class SkewFenceError(ValueError):
    """Raised when skew gate parameters or depot traffic metrics are invalid."""


class StaleVersionError(ValueError):
    """Raised when an operation or shard references a superseded or fenced norm version."""

    def __init__(self, received_version: int, active_version: int, fenced: tuple[int, ...]) -> None:
        self.received_version = received_version
        self.active_version = active_version
        self.fenced = fenced
        super().__init__(
            f"stale norm_version={received_version} rejected; active_version={active_version}, "
            f"fenced={list(fenced)}"
        )


@dataclass(frozen=True)
class SkewFenceConfig:
    """Thresholds controlling outlier depot damping and version fencing.

    ``sufficiency_reference_samples`` is the number of active samples at which a
    depot is treated as fully trustworthy.  Protection strength is interpolated
    linearly from ``0`` (zero samples) to ``1`` (reference reached), so sparse
    new depots are damped gently and long tails are preserved while mature,
    abnormal depots receive the full configured damping strength.
    """

    skew_ratio_cap: float = 3.5
    skew_damping_alpha: float = 0.45
    min_damping: float = 0.20
    ctr_floor: float = 1e-4
    min_depot_samples: int = 2
    sufficiency_reference_samples: int = 8

    def validate(self) -> None:
        if self.skew_ratio_cap <= 1.0:
            raise SkewFenceError("skew_ratio_cap must be > 1.0")
        if self.skew_damping_alpha < 0.0:
            raise SkewFenceError("skew_damping_alpha must be >= 0.0")
        if not (0.0 < self.min_damping <= 1.0):
            raise SkewFenceError("min_damping must be in (0.0, 1.0]")
        if self.ctr_floor <= 0.0:
            raise SkewFenceError("ctr_floor must be strictly positive")
        if self.min_depot_samples < 1:
            raise SkewFenceError("min_depot_samples must be >= 1")
        if self.sufficiency_reference_samples < 1:
            raise SkewFenceError("sufficiency_reference_samples must be >= 1")


@dataclass(frozen=True)
class DepotProtectionBasis:
    """Serializable audit record explaining the protection level for one depot.

    ``rationale`` is a compact human readable explanation persisted in the rule
    ledger so that every emitted ranking score can be traced back to the sample
    sufficiency and skew evidence that produced its damping factor.
    """

    depot_id: str
    active_count: int
    click_count: int
    depot_ctr: float
    impression_share: float
    skew_ratio: float
    sample_sufficiency: float
    protection_level: str
    effective_cap: float
    effective_alpha: float
    damping_factor: float
    is_outlier: bool
    rationale: str


@dataclass(frozen=True)
class DepotSkewAssessment:
    """Click-skew and traffic concentration diagnostics for one warehouse."""

    depot_id: str
    active_count: int
    click_count: int
    depot_ctr: float
    impression_share: float
    skew_ratio: float
    damping_factor: float
    is_outlier: bool
    sample_sufficiency: float = 0.0
    protection_level: str = "unknown"
    effective_cap: float = 0.0
    effective_alpha: float = 0.0
    rationale: str = ""

    def to_basis(self) -> DepotProtectionBasis:
        return DepotProtectionBasis(
            depot_id=self.depot_id,
            active_count=self.active_count,
            click_count=self.click_count,
            depot_ctr=self.depot_ctr,
            impression_share=self.impression_share,
            skew_ratio=self.skew_ratio,
            sample_sufficiency=self.sample_sufficiency,
            protection_level=self.protection_level,
            effective_cap=self.effective_cap,
            effective_alpha=self.effective_alpha,
            damping_factor=self.damping_factor,
            is_outlier=self.is_outlier,
            rationale=self.rationale,
        )


@dataclass(frozen=True)
class SkewGateDecision:
    """Gate output containing per-depot damping factors and fenced version summary."""

    active_norm_version: int
    global_ctr: float
    total_active: int
    assessments: tuple[DepotSkewAssessment, ...]
    damping_by_depot: dict[str, float]
    outlier_depots: tuple[str, ...]
    fenced_versions: tuple[int, ...]
    protection_basis: tuple[DepotProtectionBasis, ...] = ()
