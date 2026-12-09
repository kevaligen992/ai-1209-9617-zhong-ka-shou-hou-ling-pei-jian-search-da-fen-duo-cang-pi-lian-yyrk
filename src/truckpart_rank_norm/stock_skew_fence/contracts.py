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
    """Thresholds controlling outlier depot damping and version fencing."""

    skew_ratio_cap: float = 3.5
    skew_damping_alpha: float = 0.45
    min_damping: float = 0.20
    ctr_floor: float = 1e-4
    min_depot_samples: int = 2

    def validate(self) -> None:
        if self.skew_ratio_cap <= 1.0:
            raise SkewFenceError("skew_ratio_cap must be > 1.0")
        if self.skew_damping_alpha < 0.0:
            raise SkewFenceError("skew_damping_alpha must be >= 0.0")
        if not (0.0 < self.min_damping <= 1.0):
            raise SkewFenceError("min_damping must be in (0.0, 1.0]")
        if self.ctr_floor <= 0.0:
            raise SkewFenceError("ctr_floor must be strictly positive")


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
