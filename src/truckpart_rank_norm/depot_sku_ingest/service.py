"""Intake, SKU canonicalization, future-window fencing, and micro-batch slicing."""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Mapping, Sequence

from .contracts import (
    PADDING_SKU_TOKENS,
    DepotSearchImpression,
    FutureWindowLeakError,
    IngestBatchConfig,
    IngestReport,
    IngestValidationError,
    MicroBatchSlice,
)


def canonicalize_sku_code(raw_sku: str) -> str:
    """Normalize heavy-duty OEM or aftermarket part numbers into canonical tokens."""
    cleaned = "".join(ch for ch in raw_sku.strip().upper() if ch.isalnum() or ch == "_")
    if cleaned in PADDING_SKU_TOKENS:
        return "PAD_SLOT"
    return cleaned


def canonicalize_depot_id(raw_depot: str) -> str:
    """Validate and normalize a regional truck parts warehouse identifier."""
    token = raw_depot.strip().upper().replace("_", "-")
    if len(token) < 3 or not all(ch.isalnum() or ch == "-" for ch in token):
        raise IngestValidationError(f"invalid depot_id: {raw_depot!r}")
    return token


class DepotSkuIngestService:
    """Validates raw depot impressions, enforces temporal fences, and builds slices."""

    def __init__(self, config: IngestBatchConfig | None = None) -> None:
        self.config = config or IngestBatchConfig()
        self.config.validate()

    def coerce_record(self, item: DepotSearchImpression | Mapping[str, object]) -> DepotSearchImpression:
        """Convert a mapping or dataclass into a validated DepotSearchImpression."""
        if isinstance(item, DepotSearchImpression):
            depot_id = canonicalize_depot_id(item.depot_id)
            query_id = item.query_id.strip()
            slot_idx = int(item.slot_idx)
            sku_code = canonicalize_sku_code(item.sku_code)
            stock_qty = int(item.stock_qty)
            is_padding = bool(item.is_padding)
            query_ts = int(item.query_ts)
            clicked = int(item.clicked)
            features = tuple(float(v) for v in item.features)
            norm_version = int(item.norm_version)
            oem_brand = item.oem_brand.strip().upper() or "GENERIC"
        else:
            depot_id = canonicalize_depot_id(str(item.get("depot_id", "")))
            query_id = str(item.get("query_id", "")).strip()
            slot_idx = int(item.get("slot_idx", -1))
            sku_code = canonicalize_sku_code(str(item.get("sku_code", "")))
            stock_qty = int(item.get("stock_qty", 0))
            is_padding = bool(item.get("is_padding", False))
            query_ts = int(item.get("query_ts", 0))
            clicked = int(item.get("clicked", 0))
            raw_feats = item.get("features", ())
            if not isinstance(raw_feats, Sequence) or isinstance(raw_feats, (str, bytes)):
                raise IngestValidationError("features must be a numeric sequence")
            features = tuple(float(v) for v in raw_feats)
            norm_version = int(item.get("norm_version", 1))
            oem_brand = str(item.get("oem_brand", "GENERIC")).strip().upper() or "GENERIC"

        if not query_id:
            raise IngestValidationError("query_id must be non-empty")
        if slot_idx < 0:
            raise IngestValidationError(f"slot_idx must be >= 0, got {slot_idx}")
        if norm_version <= 0:
            raise IngestValidationError(f"norm_version must be >= 1, got {norm_version}")
        if len(features) != self.config.expected_feature_dim:
            raise IngestValidationError(
                f"expected {self.config.expected_feature_dim} features, got {len(features)}"
            )
        if self.config.require_known_clicked and clicked not in (0, 1):
            raise IngestValidationError(f"clicked must be 0 or 1, got {clicked}")

        effective_pad = (
            is_padding
            or stock_qty <= 0
            or sku_code in PADDING_SKU_TOKENS
            or sku_code.startswith("PAD_")
            or sku_code.startswith("EMPTY_")
        )
        if effective_pad and clicked != 0:
            # Out-of-stock padding slots cannot register valid fulfillment clicks.
            clicked = 0

        return DepotSearchImpression(
            depot_id=depot_id,
            query_id=query_id,
            slot_idx=slot_idx,
            sku_code=sku_code,
            stock_qty=stock_qty,
            is_padding=effective_pad,
            query_ts=query_ts,
            clicked=clicked,
            features=features,
            norm_version=norm_version,
            oem_brand=oem_brand,
        )

    def ingest(
        self,
        raw_items: Iterable[DepotSearchImpression | Mapping[str, object]],
        batch_size: int | None = None,
    ) -> IngestReport:
        """Validate, fence future timestamps, sort canonically, and partition slices."""
        slice_size = batch_size or self.config.micro_batch_size
        if slice_size <= 0:
            raise IngestValidationError("batch_size must be positive")

        total_raw = 0
        dedup_dropped = 0
        future_blocked = 0
        quarantined: list[DepotSearchImpression] = []
        keyed: dict[tuple[str, str, int, str], DepotSearchImpression] = {}
        ordered_list: list[DepotSearchImpression] = []

        for raw in raw_items:
            total_raw += 1
            record = self.coerce_record(raw)
            if record.query_ts > self.config.window_cutoff_ts:
                future_blocked += 1
                if self.config.future_policy == "reject":
                    raise FutureWindowLeakError(
                        depot_id=record.depot_id,
                        query_id=record.query_id,
                        query_ts=record.query_ts,
                        cutoff_ts=self.config.window_cutoff_ts,
                    )
                quarantined.append(record)
                continue

            if self.config.deduplicate_keys:
                ckey = record.canonical_key()
                if ckey in keyed:
                    dedup_dropped += 1
                keyed[ckey] = record
            else:
                ordered_list.append(record)

        if self.config.deduplicate_keys:
            accepted = tuple(keyed[k] for k in sorted(keyed))
        else:
            accepted = tuple(sorted(ordered_list, key=lambda rec: rec.canonical_key()))

        padding_marked = sum(1 for rec in accepted if rec.effective_padding())
        depot_histogram: dict[str, int] = {}
        for rec in accepted:
            depot_histogram[rec.depot_id] = depot_histogram.get(rec.depot_id, 0) + 1

        slices = self.slice_records(accepted, slice_size)
        return IngestReport(
            accepted_records=accepted,
            quarantined_records=tuple(quarantined),
            slices=slices,
            total_raw=total_raw,
            dedup_dropped=dedup_dropped,
            padding_marked=padding_marked,
            future_blocked=future_blocked,
            depot_histogram=dict(sorted(depot_histogram.items())),
        )

    def slice_records(
        self,
        records: Sequence[DepotSearchImpression],
        batch_size: int | None = None,
    ) -> tuple[MicroBatchSlice, ...]:
        """Partition canonically sorted records into deterministic micro-batches."""
        step = batch_size or self.config.micro_batch_size
        if step <= 0:
            raise IngestValidationError("batch_size must be positive")
        if not records:
            return ()

        sorted_recs = tuple(sorted(records, key=lambda r: r.canonical_key()))
        total_slices = math.ceil(len(sorted_recs) / step)
        slices: list[MicroBatchSlice] = []
        for idx in range(total_slices):
            chunk = sorted_recs[idx * step : (idx + 1) * step]
            digest_hash = hashlib.sha256()
            counts: dict[str, int] = {}
            for rec in chunk:
                counts[rec.depot_id] = counts.get(rec.depot_id, 0) + 1
                payload = (
                    f"{rec.depot_id}|{rec.query_id}|{rec.slot_idx}|{rec.sku_code}|"
                    f"{int(rec.effective_padding())}|{rec.clicked}"
                )
                digest_hash.update(payload.encode("utf-8"))
            slices.append(
                MicroBatchSlice(
                    slice_index=idx,
                    total_slices=total_slices,
                    records=chunk,
                    slice_digest=digest_hash.hexdigest()[:16],
                    depot_counts=dict(sorted(counts.items())),
                )
            )
        return tuple(slices)

    def split_by_depot(
        self,
        records: Sequence[DepotSearchImpression],
    ) -> dict[str, tuple[DepotSearchImpression, ...]]:
        """Group impressions into deterministic per-depot shards."""
        grouped: dict[str, list[DepotSearchImpression]] = {}
        for rec in sorted(records, key=lambda item: item.canonical_key()):
            grouped.setdefault(rec.depot_id, []).append(rec)
        return {depot: tuple(items) for depot, items in sorted(grouped.items())}
