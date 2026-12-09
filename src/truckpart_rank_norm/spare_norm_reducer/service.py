"""Exact anchor-shifted multi-depot statistics reduction and shard retraction."""

from __future__ import annotations

import hashlib
from decimal import Context, Decimal
from typing import Sequence

from truckpart_rank_norm.oem_pad_masker.contracts import MaskedFeatureRecord

from .contracts import (
    DepotStatShard,
    NormStatsSnapshot,
    ReducerConfig,
    ReducerError,
)


def _to_dec(value: float | str, ctx: Context) -> Decimal:
    if isinstance(value, str):
        return ctx.create_decimal(value)
    return ctx.create_decimal(repr(float(value)))


class SpareNormReducerService:
    """Computes permutation-invariant depot statistics with exact shard retraction."""

    def __init__(self, config: ReducerConfig | None = None) -> None:
        self.config = config or ReducerConfig()
        self.config.validate()
        self._ctx = Context(prec=self.config.decimal_precision)

    def empty_snapshot(self, norm_version: int = 1) -> NormStatsSnapshot:
        """Build an empty zero-count statistics snapshot."""
        dim = self.config.feature_dim
        zeros = tuple("0" for _ in range(dim))
        return NormStatsSnapshot(
            norm_version=norm_version,
            valid_count=0,
            padded_count=0,
            means=(0.0,) * dim,
            variances=(self.config.variance_floor,) * dim,
            raw_variances=(0.0,) * dim,
            anchor=zeros,
            sum_delta=zeros,
            sum_sq_delta=zeros,
            applied_shard_ids=(),
            snapshot_digest=self._digest_state(norm_version, 0, zeros, zeros, zeros),
        )

    def build_shard(
        self,
        shard_id: str,
        depot_id: str,
        records: Sequence[MaskedFeatureRecord],
        norm_version: int = 1,
    ) -> DepotStatShard:
        """Aggregate masked feature records into an anchor-shifted DepotStatShard."""
        dim = self.config.feature_dim
        ordered = sorted(records, key=lambda rec: rec.canonical_key())
        active = [rec for rec in ordered if not rec.is_masked and rec.mask_weight > 0.0]
        padded_count = len(ordered) - len(active)

        if not active:
            zeros = tuple("0" for _ in range(dim))
            return DepotStatShard(
                shard_id=shard_id,
                depot_id=depot_id,
                norm_version=norm_version,
                valid_count=0,
                padded_count=padded_count,
                anchor=zeros,
                sum_delta=zeros,
                sum_sq_delta=zeros,
                shard_digest=self._digest_state(norm_version, 0, zeros, zeros, zeros),
            )

        ctx = self._ctx
        anchor_vec = [_to_dec(val, ctx) for val in active[0].sanitized_features]
        if len(anchor_vec) != dim:
            raise ReducerError(f"record dimension {len(anchor_vec)} != expected {dim}")

        sum_d = [Decimal(0) for _ in range(dim)]
        sum_sq_d = [Decimal(0) for _ in range(dim)]

        for rec in active:
            if len(rec.sanitized_features) != dim:
                raise ReducerError("inconsistent feature dimension in shard")
            weight = _to_dec(rec.mask_weight, ctx)
            for idx in range(dim):
                x_val = _to_dec(rec.sanitized_features[idx], ctx)
                delta = ctx.subtract(x_val, anchor_vec[idx])
                w_delta = ctx.multiply(weight, delta)
                sum_d[idx] = ctx.add(sum_d[idx], w_delta)
                sq = ctx.multiply(delta, delta)
                sum_sq_d[idx] = ctx.add(sum_sq_d[idx], ctx.multiply(weight, sq))

        anchor_s = tuple(str(v) for v in anchor_vec)
        sum_s = tuple(str(v) for v in sum_d)
        sum_sq_s = tuple(str(v) for v in sum_sq_d)
        return DepotStatShard(
            shard_id=shard_id,
            depot_id=depot_id,
            norm_version=norm_version,
            valid_count=len(active),
            padded_count=padded_count,
            anchor=anchor_s,
            sum_delta=sum_s,
            sum_sq_delta=sum_sq_s,
            shard_digest=self._digest_state(norm_version, len(active), anchor_s, sum_s, sum_sq_s),
        )

    def _shift_shard_to_anchor(
        self,
        shard: DepotStatShard,
        target_anchor: Sequence[Decimal],
    ) -> tuple[list[Decimal], list[Decimal]]:
        ctx = self._ctx
        dim = self.config.feature_dim
        n_b = Decimal(shard.valid_count)
        shifted_sum: list[Decimal] = []
        shifted_sq: list[Decimal] = []
        for idx in range(dim):
            anc_b = _to_dec(shard.anchor[idx], ctx)
            s_b = _to_dec(shard.sum_delta[idx], ctx)
            q_b = _to_dec(shard.sum_sq_delta[idx], ctx)
            shift = ctx.subtract(anc_b, target_anchor[idx])
            new_s = ctx.add(s_b, ctx.multiply(n_b, shift))
            cross = ctx.multiply(Decimal(2), ctx.multiply(shift, s_b))
            n_shift_sq = ctx.multiply(n_b, ctx.multiply(shift, shift))
            new_q = ctx.add(q_b, ctx.add(cross, n_shift_sq))
            shifted_sum.append(new_s)
            shifted_sq.append(new_q)
        return shifted_sum, shifted_sq

    def _reanchor_to_mean(
        self,
        valid_count: int,
        anchor_vec: Sequence[Decimal],
        sum_d: Sequence[Decimal],
        sum_sq_d: Sequence[Decimal],
    ) -> tuple[list[Decimal], list[Decimal], list[Decimal]]:
        """Re-anchor state onto rounded mean for merge-order and retraction invariance."""
        dim = self.config.feature_dim
        if valid_count <= 0:
            zeros = [Decimal(0) for _ in range(dim)]
            return zeros, zeros, zeros
        ctx = self._ctx
        n_dec = Decimal(valid_count)
        new_anchor = [
            ctx.add(anchor_vec[idx], ctx.divide(sum_d[idx], n_dec)).quantize(Decimal("1e-12"))
            for idx in range(dim)
        ]
        new_sum: list[Decimal] = []
        new_sq: list[Decimal] = []
        for idx in range(dim):
            shift = ctx.subtract(anchor_vec[idx], new_anchor[idx])
            s_val = sum_d[idx]
            q_val = sum_sq_d[idx]
            new_sum.append(ctx.add(s_val, ctx.multiply(n_dec, shift)))
            cross = ctx.multiply(Decimal(2), ctx.multiply(shift, s_val))
            n_shift_sq = ctx.multiply(n_dec, ctx.multiply(shift, shift))
            new_sq.append(ctx.add(q_val, ctx.add(cross, n_shift_sq)))
        return new_anchor, new_sum, new_sq

    def _finalize_snapshot(
        self,
        norm_version: int,
        valid_count: int,
        padded_count: int,
        anchor_vec: Sequence[Decimal],
        sum_d: Sequence[Decimal],
        sum_sq_d: Sequence[Decimal],
        applied_ids: Sequence[str],
    ) -> NormStatsSnapshot:
        ctx = self._ctx
        dim = self.config.feature_dim
        if valid_count == 0:
            zeros = tuple("0" for _ in range(dim))
            return NormStatsSnapshot(
                norm_version=norm_version,
                valid_count=0,
                padded_count=padded_count,
                means=(0.0,) * dim,
                variances=(self.config.variance_floor,) * dim,
                raw_variances=(0.0,) * dim,
                anchor=zeros,
                sum_delta=zeros,
                sum_sq_delta=zeros,
                applied_shard_ids=tuple(sorted(applied_ids)),
                snapshot_digest=self._digest_state(norm_version, 0, zeros, zeros, zeros),
            )

        n_dec = Decimal(valid_count)
        denom = Decimal(max(1, valid_count - self.config.ddof))
        means: list[float] = []
        variances: list[float] = []
        raw_variances: list[float] = []

        for idx in range(dim):
            mean_delta = ctx.divide(sum_d[idx], n_dec)
            mean_val = ctx.add(anchor_vec[idx], mean_delta)
            n_mean_d_sq = ctx.multiply(n_dec, ctx.multiply(mean_delta, mean_delta))
            centered_sq = ctx.subtract(sum_sq_d[idx], n_mean_d_sq)
            if centered_sq < Decimal(0):
                centered_sq = Decimal(0)
            var_dec = Decimal(0) if valid_count <= self.config.ddof else ctx.divide(centered_sq, denom)
            var_f = float(var_dec)
            means.append(float(mean_val))
            raw_variances.append(var_f)
            variances.append(max(self.config.variance_floor, var_f))

        anc_s = tuple(str(v) for v in anchor_vec)
        sum_s = tuple(str(v) for v in sum_d)
        sq_s = tuple(str(v) for v in sum_sq_d)
        return NormStatsSnapshot(
            norm_version=norm_version,
            valid_count=valid_count,
            padded_count=padded_count,
            means=tuple(means),
            variances=tuple(variances),
            raw_variances=tuple(raw_variances),
            anchor=anc_s,
            sum_delta=sum_s,
            sum_sq_delta=sq_s,
            applied_shard_ids=tuple(sorted(applied_ids)),
            snapshot_digest=self._digest_state(norm_version, valid_count, anc_s, sum_s, sq_s),
        )

    def merge_shards(
        self,
        shards: Sequence[DepotStatShard],
        base: NormStatsSnapshot | None = None,
        norm_version: int | None = None,
    ) -> NormStatsSnapshot:
        """Merge depot shards deterministically in canonical shard_id order."""
        dim = self.config.feature_dim
        ctx = self._ctx
        if base is None:
            resolved_ver = norm_version if norm_version is not None else (shards[0].norm_version if shards else 1)
            cur_valid = 0
            cur_padded = 0
            anchor_vec = [Decimal(0) for _ in range(dim)]
            sum_d = [Decimal(0) for _ in range(dim)]
            sum_sq_d = [Decimal(0) for _ in range(dim)]
            applied_ids: set[str] = set()
        else:
            resolved_ver = norm_version if norm_version is not None else base.norm_version
            cur_valid = base.valid_count
            cur_padded = base.padded_count
            anchor_vec = [_to_dec(v, ctx) for v in base.anchor]
            sum_d = [_to_dec(v, ctx) for v in base.sum_delta]
            sum_sq_d = [_to_dec(v, ctx) for v in base.sum_sq_delta]
            applied_ids = set(base.applied_shard_ids)

        ordered_shards = sorted(shards, key=lambda s: (s.depot_id, s.shard_id))
        for shard in ordered_shards:
            if shard.norm_version != resolved_ver:
                raise ReducerError(
                    f"shard {shard.shard_id} norm_version={shard.norm_version} != active {resolved_ver}"
                )
            if shard.shard_id in applied_ids:
                raise ReducerError(f"duplicate shard_id merge blocked: {shard.shard_id}")
            applied_ids.add(shard.shard_id)
            cur_padded += shard.padded_count
            if shard.valid_count == 0:
                continue
            if cur_valid == 0:
                anchor_vec = [_to_dec(v, ctx) for v in shard.anchor]
                sum_d = [_to_dec(v, ctx) for v in shard.sum_delta]
                sum_sq_d = [_to_dec(v, ctx) for v in shard.sum_sq_delta]
                cur_valid = shard.valid_count
            else:
                # Choose minimum lexicographic-independent anchor by picking min Decimal per dim
                # after shifting both states into the shared anchor of the existing accumulator.
                sh_sum, sh_sq = self._shift_shard_to_anchor(shard, anchor_vec)
                for idx in range(dim):
                    sum_d[idx] = ctx.add(sum_d[idx], sh_sum[idx])
                    sum_sq_d[idx] = ctx.add(sum_sq_d[idx], sh_sq[idx])
                cur_valid += shard.valid_count

        # Normalize anchor so snapshots produced from any merge order share exact canonical state.
        if cur_valid > 0:
            anchor_vec, sum_d, sum_sq_d = self._reanchor_to_mean(
                cur_valid, anchor_vec, sum_d, sum_sq_d
            )

        return self._finalize_snapshot(
            norm_version=resolved_ver,
            valid_count=cur_valid,
            padded_count=cur_padded,
            anchor_vec=anchor_vec,
            sum_d=sum_d,
            sum_sq_d=sum_sq_d,
            applied_ids=sorted(applied_ids),
        )

    def retract_shard(self, snapshot: NormStatsSnapshot, shard: DepotStatShard) -> NormStatsSnapshot:
        """Subtract a previously merged DepotStatShard with zero residual drift."""
        if shard.shard_id not in snapshot.applied_shard_ids:
            raise ReducerError(f"cannot retract unknown shard_id: {shard.shard_id}")
        if shard.norm_version != snapshot.norm_version:
            raise ReducerError(
                f"shard {shard.shard_id} version {shard.norm_version} != snapshot {snapshot.norm_version}"
            )
        if shard.valid_count > snapshot.valid_count:
            raise ReducerError("retraction valid_count exceeds snapshot valid_count")

        ctx = self._ctx
        dim = self.config.feature_dim
        remaining_ids = [sid for sid in snapshot.applied_shard_ids if sid != shard.shard_id]
        new_valid = snapshot.valid_count - shard.valid_count
        new_padded = max(0, snapshot.padded_count - shard.padded_count)

        if new_valid == 0:
            zeros = [Decimal(0) for _ in range(dim)]
            return self._finalize_snapshot(
                norm_version=snapshot.norm_version,
                valid_count=0,
                padded_count=new_padded,
                anchor_vec=zeros,
                sum_d=zeros,
                sum_sq_d=zeros,
                applied_ids=remaining_ids,
            )

        anchor_vec = [_to_dec(v, ctx) for v in snapshot.anchor]
        sum_d = [_to_dec(v, ctx) for v in snapshot.sum_delta]
        sum_sq_d = [_to_dec(v, ctx) for v in snapshot.sum_sq_delta]

        if shard.valid_count > 0:
            sh_sum, sh_sq = self._shift_shard_to_anchor(shard, anchor_vec)
            for idx in range(dim):
                sum_d[idx] = ctx.subtract(sum_d[idx], sh_sum[idx])
                sum_sq_d[idx] = ctx.subtract(sum_sq_d[idx], sh_sq[idx])

        anchor_vec, sum_d, sum_sq_d = self._reanchor_to_mean(
            new_valid, anchor_vec, sum_d, sum_sq_d
        )
        return self._finalize_snapshot(
            norm_version=snapshot.norm_version,
            valid_count=new_valid,
            padded_count=new_padded,
            anchor_vec=anchor_vec,
            sum_d=sum_d,
            sum_sq_d=sum_sq_d,
            applied_ids=remaining_ids,
        )

    @staticmethod
    def _digest_state(
        norm_version: int,
        valid_count: int,
        anchor: Sequence[str],
        sum_delta: Sequence[str],
        sum_sq_delta: Sequence[str],
    ) -> str:
        payload = (
            f"v={norm_version}|n={valid_count}|"
            + ",".join(anchor)
            + "|"
            + ",".join(sum_delta)
            + "|"
            + ",".join(sum_sq_delta)
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
