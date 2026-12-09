"""Padding zeroing, sentinel rejection, and overflow-safe feature scaling."""

from __future__ import annotations

import math
from typing import Sequence

from truckpart_rank_norm.depot_sku_ingest.contracts import DepotSearchImpression

from .contracts import (
    MaskerConfig,
    MaskedBatchResult,
    MaskedFeatureRecord,
    ScaleGuardError,
)


class OemPadMaskerService:
    """Applies strict zero-contribution masks and stabilized scaling to slot features."""

    def __init__(self, config: MaskerConfig | None = None) -> None:
        self.config = config or MaskerConfig()
        self.config.validate()

    def is_sentinel_value(self, value: float) -> bool:
        """Return True if value is non-finite or matches configured missing sentinels."""
        if not math.isfinite(value):
            return True
        for sentinel in self.config.sentinel_values:
            if abs(value - sentinel) <= self.config.sentinel_tol:
                return True
        return False

    def sanitize_vector(self, raw_features: Sequence[float]) -> tuple[tuple[float, ...], bool]:
        """Validate dimensionality and detect non-finite or sentinel feature entries."""
        if len(raw_features) != self.config.feature_dim:
            raise ScaleGuardError(
                f"feature vector length {len(raw_features)} != expected {self.config.feature_dim}"
            )
        cleaned: list[float] = []
        has_bad = False
        for val in raw_features:
            fval = float(val)
            if self.is_sentinel_value(fval):
                has_bad = True
                cleaned.append(0.0)
            else:
                cleaned.append(fval)
        if has_bad:
            return tuple(0.0 for _ in range(self.config.feature_dim)), True
        return tuple(cleaned), False

    def compute_safe_scales(self, variances: Sequence[float]) -> tuple[tuple[float, ...], tuple[int, ...]]:
        """Compute floored inverse standard deviations and identify zero-variance dimensions."""
        if len(variances) != self.config.feature_dim:
            raise ScaleGuardError("variances length does not match feature_dim")
        inv_stds: list[float] = []
        zero_dims: list[int] = []
        floor = self.config.variance_floor
        for idx, raw_var in enumerate(variances):
            fvar = float(raw_var)
            if not math.isfinite(fvar) or fvar <= floor:
                zero_dims.append(idx)
                inv_stds.append(1.0 / math.sqrt(floor))
            else:
                inv_stds.append(1.0 / math.sqrt(fvar))
        return tuple(inv_stds), tuple(zero_dims)

    def scale_vector(
        self,
        features: Sequence[float],
        means: Sequence[float],
        inv_stds: Sequence[float],
        mask_weight: float,
    ) -> tuple[float, ...]:
        """Center, scale, and clip features while guaranteeing zero output when masked."""
        if mask_weight <= 0.0:
            return tuple(0.0 for _ in range(self.config.feature_dim))
        if len(means) != self.config.feature_dim or len(inv_stds) != self.config.feature_dim:
            raise ScaleGuardError("means/inv_stds dimension mismatch")
        clip = self.config.zscore_clip
        scaled: list[float] = []
        for idx in range(self.config.feature_dim):
            delta = float(features[idx]) - float(means[idx])
            zval = delta * float(inv_stds[idx])
            if not math.isfinite(zval):
                zval = 0.0
            elif zval > clip:
                zval = clip
            elif zval < -clip:
                zval = -clip
            scaled.append(zval * mask_weight)
        return tuple(scaled)

    def mask_and_scale_batch(
        self,
        impressions: Sequence[DepotSearchImpression],
        means: Sequence[float] | None = None,
        variances: Sequence[float] | None = None,
    ) -> MaskedBatchResult:
        """Mask padding/sentinel slots to zero and scale active slots safely."""
        dim = self.config.feature_dim
        resolved_means = tuple(float(v) for v in means) if means is not None else (0.0,) * dim
        resolved_vars = tuple(float(v) for v in variances) if variances is not None else (1.0,) * dim
        inv_stds, zero_dims = self.compute_safe_scales(resolved_vars)

        masked_records: list[MaskedFeatureRecord] = []
        active_count = 0
        padding_count = 0
        sentinel_count = 0

        for imp in sorted(impressions, key=lambda rec: rec.canonical_key()):
            sanitized, has_sentinel = self.sanitize_vector(imp.features)
            is_pad = imp.effective_padding()
            if is_pad:
                padding_count += 1
                mask_weight = 0.0
                reason = "out_of_stock_padding"
                sanitized = (0.0,) * dim
                scaled = (0.0,) * dim
                is_masked = True
            elif has_sentinel:
                sentinel_count += 1
                mask_weight = 0.0
                reason = "sentinel_or_nonfinite"
                scaled = (0.0,) * dim
                is_masked = True
            else:
                active_count += 1
                mask_weight = 1.0
                reason = "active"
                scaled = self.scale_vector(sanitized, resolved_means, inv_stds, mask_weight)
                is_masked = False

            masked_records.append(
                MaskedFeatureRecord(
                    depot_id=imp.depot_id,
                    query_id=imp.query_id,
                    slot_idx=imp.slot_idx,
                    sku_code=imp.sku_code,
                    norm_version=imp.norm_version,
                    clicked=0 if is_masked else imp.clicked,
                    mask_weight=mask_weight,
                    is_masked=is_masked,
                    mask_reason=reason,
                    sanitized_features=sanitized,
                    scaled_features=scaled,
                )
            )

        return MaskedBatchResult(
            records=tuple(masked_records),
            active_count=active_count,
            masked_padding_count=padding_count,
            masked_sentinel_count=sentinel_count,
            zero_var_dims=zero_dims,
        )

    def stabilized_sigmoid(self, raw_logit: float) -> float:
        """Compute bounded logistic probability without overflow or underflow."""
        if not math.isfinite(raw_logit):
            return 0.5
        clamped = max(-self.config.logit_clamp, min(self.config.logit_clamp, float(raw_logit)))
        if clamped >= 0.0:
            exp_neg = math.exp(-clamped)
            return 1.0 / (1.0 + exp_neg)
        exp_pos = math.exp(clamped)
        return exp_pos / (1.0 + exp_pos)

    def stabilized_masked_softmax(
        self,
        raw_logits: Sequence[float],
        masks: Sequence[float],
    ) -> tuple[float, ...]:
        """Compute masked probability weights with shift-stabilized exponents."""
        if len(raw_logits) != len(masks):
            raise ScaleGuardError("raw_logits and masks must have identical lengths")
        if not raw_logits:
            return ()

        active_indices = [
            idx
            for idx, (val, m) in enumerate(zip(raw_logits, masks))
            if m > 0.0 and math.isfinite(val)
        ]
        if not active_indices:
            return tuple(0.0 for _ in raw_logits)

        max_logit = max(float(raw_logits[idx]) for idx in active_indices)
        clamp = max(self.config.logit_clamp, 40.0)
        exps: dict[int, float] = {}
        for idx in active_indices:
            shifted = max(-clamp, min(0.0, float(raw_logits[idx]) - max_logit))
            exps[idx] = math.exp(shifted) * float(masks[idx])
        total = sum(exps.values())
        if total <= 0.0 or not math.isfinite(total):
            uniform = 1.0 / len(active_indices)
            return tuple(uniform if idx in exps else 0.0 for idx in range(len(raw_logits)))
        return tuple((exps[idx] / total) if idx in exps else 0.0 for idx in range(len(raw_logits)))
