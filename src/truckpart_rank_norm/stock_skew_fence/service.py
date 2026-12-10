"""Warehouse click-skew damping and version-isolation gate."""

from __future__ import annotations

import math
from typing import Iterable, Mapping, Sequence

from truckpart_rank_norm.depot_sku_ingest.contracts import DepotSearchImpression
from truckpart_rank_norm.rank_weight_accum.contracts import GradientShardDelta
from truckpart_rank_norm.spare_norm_reducer.contracts import DepotStatShard

from .contracts import (
    DepotProtectionBasis,
    DepotSkewAssessment,
    SkewFenceConfig,
    SkewGateDecision,
    StaleVersionError,
)


def _protection_level(sufficiency: float) -> str:
    """Map a 0..1 sample sufficiency ratio onto an auditable protection tier."""
    if sufficiency >= 0.75:
        return "strict"
    if sufficiency >= 0.50:
        return "standard"
    if sufficiency >= 0.25:
        return "guarded"
    if sufficiency > 0.0:
        return "light"
    return "none"



class StockSkewFenceService:
    """Detects outlier warehouse skew and blocks stale-version state mutations."""

    def __init__(
        self,
        config: SkewFenceConfig | None = None,
        active_norm_version: int = 1,
    ) -> None:
        self.config = config or SkewFenceConfig()
        self.config.validate()
        self._active_norm_version = int(active_norm_version)
        self._fenced_versions: set[int] = set()

    @property
    def active_norm_version(self) -> int:
        return self._active_norm_version

    @property
    def fenced_versions(self) -> tuple[int, ...]:
        return tuple(sorted(self._fenced_versions))

    def synchronize_version(
        self,
        active_version: int,
        fenced_versions: Iterable[int] = (),
    ) -> None:
        """Align the fence with the authoritative ledger version and retired revisions."""
        self._active_norm_version = int(active_version)
        for ver in fenced_versions:
            v_int = int(ver)
            if v_int != self._active_norm_version:
                self._fenced_versions.add(v_int)
        self._fenced_versions.discard(self._active_norm_version)

    def record_rollback(
        self,
        target_version: int,
        invalidated_versions: Iterable[int],
    ) -> None:
        """Switch active version back to target_version and isolate invalidated versions."""
        target = int(target_version)
        for ver in invalidated_versions:
            v_int = int(ver)
            if v_int != target:
                self._fenced_versions.add(v_int)
        self._active_norm_version = target
        self._fenced_versions.discard(target)

    def validate_version(self, norm_version: int) -> None:
        """Raise StaleVersionError if norm_version is fenced or mismatched."""
        ver = int(norm_version)
        if ver in self._fenced_versions or ver != self._active_norm_version:
            raise StaleVersionError(
                received_version=ver,
                active_version=self._active_norm_version,
                fenced=self.fenced_versions,
            )

    def filter_shards_by_version(
        self,
        shards: Sequence[DepotStatShard],
    ) -> tuple[tuple[DepotStatShard, ...], tuple[DepotStatShard, ...]]:
        """Partition shards into (accepted, quarantined) according to active norm version."""
        accepted: list[DepotStatShard] = []
        quarantined: list[DepotStatShard] = []
        for shard in sorted(shards, key=lambda s: (s.depot_id, s.shard_id)):
            if shard.norm_version in self._fenced_versions or shard.norm_version != self._active_norm_version:
                quarantined.append(shard)
            else:
                accepted.append(shard)
        return tuple(accepted), tuple(quarantined)

    def filter_deltas_by_version(
        self,
        deltas: Sequence[GradientShardDelta],
    ) -> tuple[tuple[GradientShardDelta, ...], tuple[GradientShardDelta, ...]]:
        """Partition gradient deltas into (accepted, quarantined) by norm version."""
        accepted: list[GradientShardDelta] = []
        quarantined: list[GradientShardDelta] = []
        for delta in sorted(deltas, key=lambda d: (d.depot_id, d.delta_id)):
            if delta.norm_version in self._fenced_versions or delta.norm_version != self._active_norm_version:
                quarantined.append(delta)
            else:
                accepted.append(delta)
        return tuple(accepted), tuple(quarantined)

    def evaluate_skew(
        self,
        impressions: Sequence[DepotSearchImpression],
        enforce_version_fence: bool = True,
    ) -> SkewGateDecision:
        """Assess per-depot CTR and traffic skew and compute bounded damping factors.

        Protection strength is scaled by each depot's sample sufficiency: a
        sparse new depot is only lightly damped (preserving the long tail), while
        a mature depot receives the full configured damping strength.  The basis
        for every factor is returned so callers can persist it in the ledger.
        """
        active_by_depot: dict[str, int] = {}
        clicks_by_depot: dict[str, int] = {}
        total_active = 0
        total_clicks = 0

        for imp in sorted(impressions, key=lambda r: r.canonical_key()):
            if enforce_version_fence:
                self.validate_version(imp.norm_version)
            if imp.effective_padding():
                continue
            total_active += 1
            total_clicks += imp.clicked
            active_by_depot[imp.depot_id] = active_by_depot.get(imp.depot_id, 0) + 1
            clicks_by_depot[imp.depot_id] = clicks_by_depot.get(imp.depot_id, 0) + imp.clicked

        if total_active == 0:
            return SkewGateDecision(
                active_norm_version=self._active_norm_version,
                global_ctr=0.0,
                total_active=0,
                assessments=(),
                damping_by_depot={},
                outlier_depots=(),
                fenced_versions=self.fenced_versions,
                protection_basis=(),
            )

        global_ctr = total_clicks / total_active
        num_depots = len(active_by_depot)
        even_share = 1.0 / max(1, num_depots)
        reference = float(self.config.sufficiency_reference_samples)
        assessments: list[DepotSkewAssessment] = []
        damping_by_depot: dict[str, float] = {}
        outlier_depots: list[str] = []
        basis: list[DepotProtectionBasis] = []

        for depot_id in sorted(active_by_depot):
            d_active = active_by_depot[depot_id]
            d_clicks = clicks_by_depot[depot_id]
            d_ctr = d_clicks / d_active
            share = d_active / total_active
            sufficiency = min(1.0, d_active / reference)
            level = _protection_level(sufficiency)

            if num_depots < 2 or d_active < self.config.min_depot_samples:
                skew_ratio = 1.0
            else:
                ctr_ratio = d_ctr / max(global_ctr, self.config.ctr_floor)
                share_ratio = share / even_share
                skew_ratio = max(ctr_ratio, share_ratio)

            # Effective thresholds interpolate from lenient (sufficiency 0) to the
            # configured strictness (sufficiency 1).  Sparse depots are harder to
            # flag and, when flagged, are damped more gently.
            effective_cap = self.config.skew_ratio_cap + (1.0 - sufficiency) * (
                self.config.skew_ratio_cap - 1.0
            ) * 4.0
            effective_alpha = self.config.skew_damping_alpha * sufficiency

            is_outlier = num_depots >= 2 and skew_ratio > effective_cap
            if is_outlier:
                excess = skew_ratio - effective_cap
                raw_damp = 1.0 / (1.0 + effective_alpha * math.log1p(excess))
                damping = max(self.config.min_damping, min(1.0, raw_damp))
                # Restore some leniency for sparse depots: never damp below the
                # interpolation between unit damping and full strength.
                damping = 1.0 - (1.0 - damping) * sufficiency
                damping = max(self.config.min_damping, min(1.0, damping))
                outlier_depots.append(depot_id)
            else:
                damping = 1.0

            if num_depots < 2:
                reason = "single depot: skew comparison not applicable"
            elif level == "none":
                reason = "no active samples"
            elif is_outlier:
                reason = (
                    f"skew_ratio={skew_ratio:.4f} exceeds sufficiency-adjusted cap "
                    f"{effective_cap:.4f} (samples={d_active}/{self.config.sufficiency_reference_samples})"
                )
            else:
                reason = (
                    f"within sufficiency-adjusted cap {effective_cap:.4f} "
                    f"(skew_ratio={skew_ratio:.4f}, samples={d_active}/{self.config.sufficiency_reference_samples})"
                )

            damping_by_depot[depot_id] = damping
            assessments.append(
                DepotSkewAssessment(
                    depot_id=depot_id,
                    active_count=d_active,
                    click_count=d_clicks,
                    depot_ctr=d_ctr,
                    impression_share=share,
                    skew_ratio=skew_ratio,
                    damping_factor=damping,
                    is_outlier=is_outlier,
                    sample_sufficiency=sufficiency,
                    protection_level=level,
                    effective_cap=effective_cap,
                    effective_alpha=effective_alpha,
                    rationale=reason,
                )
            )
            basis.append(
                DepotProtectionBasis(
                    depot_id=depot_id,
                    active_count=d_active,
                    click_count=d_clicks,
                    depot_ctr=d_ctr,
                    impression_share=share,
                    skew_ratio=skew_ratio,
                    sample_sufficiency=sufficiency,
                    protection_level=level,
                    effective_cap=effective_cap,
                    effective_alpha=effective_alpha,
                    damping_factor=damping,
                    is_outlier=is_outlier,
                    rationale=reason,
                )
            )

        return SkewGateDecision(
            active_norm_version=self._active_norm_version,
            global_ctr=global_ctr,
            total_active=total_active,
            assessments=tuple(assessments),
            damping_by_depot=damping_by_depot,
            outlier_depots=tuple(outlier_depots),
            fenced_versions=self.fenced_versions,
            protection_basis=tuple(basis),
        )
