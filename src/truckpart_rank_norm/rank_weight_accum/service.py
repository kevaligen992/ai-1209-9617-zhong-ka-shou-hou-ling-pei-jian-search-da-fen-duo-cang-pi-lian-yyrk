"""Permutation-invariant gradient accumulation, L2 clipping, and weight stepping."""

from __future__ import annotations

import hashlib
import math
from decimal import Context, Decimal
from typing import Sequence

from truckpart_rank_norm.oem_pad_masker.contracts import MaskedFeatureRecord

from .contracts import (
    GradientShardDelta,
    WeightAccumConfig,
    WeightAccumError,
    WeightStateSnapshot,
)


class RankWeightAccumService:
    """Computes exact micro-batch ranking gradients and applies clipped updates."""

    def __init__(self, config: WeightAccumConfig | None = None) -> None:
        self.config = config or WeightAccumConfig()
        self.config.validate()
        self._ctx = Context(prec=self.config.decimal_precision)

    def initial_state(
        self,
        norm_version: int = 1,
        initial_weights: Sequence[float] | None = None,
    ) -> WeightStateSnapshot:
        """Create an initial ranking weight state snapshot."""
        dim = self.config.feature_dim
        if initial_weights is None:
            weights = tuple(0.25 if idx == 0 else 0.1 for idx in range(dim))
        else:
            if len(initial_weights) != dim:
                raise WeightAccumError("initial_weights length mismatch")
            weights = tuple(float(w) for w in initial_weights)
        return WeightStateSnapshot(
            norm_version=norm_version,
            step_index=0,
            weights=weights,
            last_learning_rate=self.config.base_learning_rate,
            last_grad_norm=0.0,
            last_mean_loss=0.0,
            cumulative_active_samples=0,
            state_digest=self._digest_weights(norm_version, 0, weights),
        )

    def scheduled_learning_rate(self, step_index: int) -> float:
        """Compute inverse-decay learning rate for the given optimizer step."""
        if step_index < 0:
            raise WeightAccumError("step_index must be >= 0")
        return self.config.base_learning_rate / (1.0 + self.config.lr_decay_rate * step_index)

    def score_record(self, weights: Sequence[float], record: MaskedFeatureRecord) -> float:
        """Score a single masked feature record; masked slots always score 0.0."""
        if record.is_masked or record.mask_weight <= 0.0:
            return 0.0
        if len(weights) != len(record.scaled_features):
            raise WeightAccumError("weights and scaled_features dimension mismatch")
        total = 0.0
        for w, x in zip(weights, record.scaled_features):
            total += float(w) * float(x)
        return total * record.mask_weight

    def _stabilized_prob_and_loss(self, logit: float, clicked: int) -> tuple[float, float]:
        clamp = self.config.logit_clamp
        bounded = max(-clamp, min(clamp, float(logit)))
        if bounded >= 0.0:
            exp_neg = math.exp(-bounded)
            prob = 1.0 / (1.0 + exp_neg)
            log_one_plus = math.log1p(exp_neg)
            loss = (1 - clicked) * bounded + log_one_plus
        else:
            exp_pos = math.exp(bounded)
            prob = exp_pos / (1.0 + exp_pos)
            log_one_plus = math.log1p(exp_pos)
            loss = -clicked * bounded + log_one_plus
        return prob, loss

    def accumulate_shard_delta(
        self,
        delta_id: str,
        depot_id: str,
        records: Sequence[MaskedFeatureRecord],
        state: WeightStateSnapshot,
        depot_damping: float = 1.0,
    ) -> GradientShardDelta:
        """Accumulate exact sorted-key gradients over active slots in a shard."""
        dim = self.config.feature_dim
        if len(state.weights) != dim:
            raise WeightAccumError("state weights dimension mismatch")
        if depot_damping <= 0.0 or not math.isfinite(depot_damping):
            raise WeightAccumError(f"invalid depot_damping: {depot_damping}")

        ordered = sorted(records, key=lambda rec: rec.canonical_key())
        ctx = self._ctx
        damp_dec = ctx.create_decimal(repr(float(depot_damping)))
        grad_sum = [Decimal(0) for _ in range(dim)]
        loss_sum = Decimal(0)
        active_samples = 0
        padded_samples = 0

        for rec in ordered:
            if rec.norm_version != state.norm_version:
                raise WeightAccumError(
                    f"record {rec.sku_code} norm_version={rec.norm_version} != state {state.norm_version}"
                )
            if rec.is_masked or rec.mask_weight <= 0.0:
                padded_samples += 1
                continue

            active_samples += 1
            logit = self.score_record(state.weights, rec)
            prob, loss = self._stabilized_prob_and_loss(logit, rec.clicked)
            err_dec = ctx.create_decimal(repr(prob - float(rec.clicked)))
            weight_dec = ctx.multiply(ctx.create_decimal(repr(rec.mask_weight)), damp_dec)
            scaled_err = ctx.multiply(err_dec, weight_dec)

            for idx in range(dim):
                x_dec = ctx.create_decimal(repr(float(rec.scaled_features[idx])))
                grad_sum[idx] = ctx.add(grad_sum[idx], ctx.multiply(scaled_err, x_dec))
            loss_sum = ctx.add(loss_sum, ctx.multiply(ctx.create_decimal(repr(loss)), weight_dec))

        grad_str = tuple(str(g) for g in grad_sum)
        loss_str = str(loss_sum)
        return GradientShardDelta(
            delta_id=delta_id,
            depot_id=depot_id,
            norm_version=state.norm_version,
            active_samples=active_samples,
            padded_samples=padded_samples,
            grad_sum=grad_str,
            loss_sum=loss_str,
            delta_digest=self._digest_delta(state.norm_version, active_samples, grad_str, loss_str),
        )

    def merge_deltas(
        self,
        deltas: Sequence[GradientShardDelta],
        expected_version: int,
    ) -> GradientShardDelta:
        """Deterministically reduce multiple gradient deltas into one combined delta."""
        dim = self.config.feature_dim
        ctx = self._ctx
        grad_sum = [Decimal(0) for _ in range(dim)]
        loss_sum = Decimal(0)
        active_samples = 0
        padded_samples = 0
        seen_ids: set[str] = set()

        for delta in sorted(deltas, key=lambda d: (d.depot_id, d.delta_id)):
            if delta.norm_version != expected_version:
                raise WeightAccumError(
                    f"delta {delta.delta_id} version={delta.norm_version} != expected {expected_version}"
                )
            if delta.delta_id in seen_ids:
                raise WeightAccumError(f"duplicate delta_id in merge: {delta.delta_id}")
            seen_ids.add(delta.delta_id)
            active_samples += delta.active_samples
            padded_samples += delta.padded_samples
            if delta.active_samples == 0:
                continue
            for idx in range(dim):
                grad_sum[idx] = ctx.add(grad_sum[idx], ctx.create_decimal(delta.grad_sum[idx]))
            loss_sum = ctx.add(loss_sum, ctx.create_decimal(delta.loss_sum))

        grad_str = tuple(str(g) for g in grad_sum)
        loss_str = str(loss_sum)
        return GradientShardDelta(
            delta_id="merged",
            depot_id="ALL",
            norm_version=expected_version,
            active_samples=active_samples,
            padded_samples=padded_samples,
            grad_sum=grad_str,
            loss_sum=loss_str,
            delta_digest=self._digest_delta(expected_version, active_samples, grad_str, loss_str),
        )

    def apply_gradient_step(
        self,
        state: WeightStateSnapshot,
        deltas: Sequence[GradientShardDelta],
    ) -> WeightStateSnapshot:
        """Average accumulated gradients, apply L2 clipping, and step weights."""
        merged = self.merge_deltas(deltas, expected_version=state.norm_version)
        if merged.active_samples == 0:
            return state

        dim = self.config.feature_dim
        ctx = self._ctx
        n_dec = Decimal(merged.active_samples)
        mean_grads: list[float] = []
        for idx in range(dim):
            g_avg = float(ctx.divide(ctx.create_decimal(merged.grad_sum[idx]), n_dec))
            g_reg = g_avg + self.config.l2_reg * state.weights[idx]
            mean_grads.append(g_reg)

        grad_norm = math.sqrt(sum(g * g for g in mean_grads))
        clip_scale = 1.0
        if grad_norm > self.config.grad_clip_l2:
            clip_scale = self.config.grad_clip_l2 / grad_norm

        lr = self.scheduled_learning_rate(state.step_index)
        new_weights = tuple(
            state.weights[idx] - lr * (mean_grads[idx] * clip_scale)
            for idx in range(dim)
        )
        mean_loss = float(ctx.divide(ctx.create_decimal(merged.loss_sum), n_dec))
        next_step = state.step_index + 1

        return WeightStateSnapshot(
            norm_version=state.norm_version,
            step_index=next_step,
            weights=new_weights,
            last_learning_rate=lr,
            last_grad_norm=min(grad_norm, self.config.grad_clip_l2),
            last_mean_loss=mean_loss,
            cumulative_active_samples=state.cumulative_active_samples + merged.active_samples,
            state_digest=self._digest_weights(state.norm_version, next_step, new_weights),
        )

    @staticmethod
    def _digest_delta(
        norm_version: int,
        active_samples: int,
        grad_sum: Sequence[str],
        loss_sum: str,
    ) -> str:
        payload = f"v={norm_version}|n={active_samples}|" + ",".join(grad_sum) + f"|{loss_sum}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _digest_weights(norm_version: int, step_index: int, weights: Sequence[float]) -> str:
        payload = f"v={norm_version}|s={step_index}|" + ",".join(f"{w:.12g}" for w in weights)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
