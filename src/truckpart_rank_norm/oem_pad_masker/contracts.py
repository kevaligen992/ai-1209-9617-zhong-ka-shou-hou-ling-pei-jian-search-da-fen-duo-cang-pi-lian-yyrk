"""Data contracts for OEM padding masks and variance-floored feature scaling."""

from __future__ import annotations

from dataclasses import dataclass


class ScaleGuardError(ValueError):
    """Raised when feature scaling parameters violate finite bounds."""


@dataclass(frozen=True)
class MaskerConfig:
    """Parameters governing zero-contribution masks and numerical clamping."""

    feature_dim: int = 5
    variance_floor: float = 1e-6
    logit_clamp: float = 40.0
    zscore_clip: float = 12.0
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0, 999999.0)
    sentinel_tol: float = 1e-9

    def validate(self) -> None:
        if self.feature_dim <= 0:
            raise ScaleGuardError("feature_dim must be positive")
        if self.variance_floor <= 0.0:
            raise ScaleGuardError("variance_floor must be strictly positive")
        if self.logit_clamp <= 0.0:
            raise ScaleGuardError("logit_clamp must be positive")
        if self.zscore_clip <= 0.0:
            raise ScaleGuardError("zscore_clip must be positive")


@dataclass(frozen=True)
class MaskedFeatureRecord:
    """Feature record decorated with zero-contribution mask and stabilized values."""

    depot_id: str
    query_id: str
    slot_idx: int
    sku_code: str
    norm_version: int
    clicked: int
    mask_weight: float
    is_masked: bool
    mask_reason: str
    sanitized_features: tuple[float, ...]
    scaled_features: tuple[float, ...]

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.depot_id, self.query_id, self.slot_idx, self.sku_code)


@dataclass(frozen=True)
class MaskedBatchResult:
    """Result of masking and scaling a batch of depot impressions."""

    records: tuple[MaskedFeatureRecord, ...]
    active_count: int
    masked_padding_count: int
    masked_sentinel_count: int
    zero_var_dims: tuple[int, ...]

    def active_records(self) -> tuple[MaskedFeatureRecord, ...]:
        return tuple(rec for rec in self.records if not rec.is_masked)
