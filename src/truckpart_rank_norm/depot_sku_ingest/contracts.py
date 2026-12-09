"""Data contracts for multi-depot spare-part search impression intake."""

from __future__ import annotations

from dataclasses import dataclass, field

DEFAULT_FEATURE_NAMES: tuple[str, ...] = (
    "oem_fit_score",
    "lead_time_hours",
    "tonnage_match",
    "inventory_depth",
    "unit_price_log",
)

PADDING_SKU_TOKENS: frozenset[str] = frozenset({"", "PAD_SLOT", "OOS_PAD", "EMPTY_SLOT", "NULL_SKU"})


class IngestValidationError(ValueError):
    """Raised when a warehouse impression violates structural invariants."""


class FutureWindowLeakError(ValueError):
    """Raised when an impression timestamp exceeds the active cutoff window."""

    def __init__(self, depot_id: str, query_id: str, query_ts: int, cutoff_ts: int) -> None:
        self.depot_id = depot_id
        self.query_id = query_id
        self.query_ts = query_ts
        self.cutoff_ts = cutoff_ts
        super().__init__(
            f"future timestamp leak detected: depot={depot_id} query={query_id} "
            f"query_ts={query_ts} > cutoff_ts={cutoff_ts}"
        )


@dataclass(frozen=True)
class IngestBatchConfig:
    """Configuration controlling SKU normalization, padding rules, and time fence."""

    window_cutoff_ts: int = 1760000000
    expected_feature_dim: int = 5
    micro_batch_size: int = 16
    future_policy: str = "reject"
    deduplicate_keys: bool = True
    require_known_clicked: bool = True

    def validate(self) -> None:
        if self.expected_feature_dim <= 0:
            raise IngestValidationError("expected_feature_dim must be positive")
        if self.micro_batch_size <= 0:
            raise IngestValidationError("micro_batch_size must be positive")
        if self.future_policy not in {"reject", "quarantine"}:
            raise IngestValidationError(f"unsupported future_policy: {self.future_policy}")


@dataclass(frozen=True)
class DepotSearchImpression:
    """Single search ranking slot record emitted by a regional parts depot."""

    depot_id: str
    query_id: str
    slot_idx: int
    sku_code: str
    stock_qty: int
    is_padding: bool
    query_ts: int
    clicked: int
    features: tuple[float, ...]
    norm_version: int = 1
    oem_brand: str = "GENERIC"

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.depot_id, self.query_id, self.slot_idx, self.sku_code)

    def effective_padding(self) -> bool:
        upper_sku = self.sku_code.strip().upper()
        return (
            self.is_padding
            or self.stock_qty <= 0
            or upper_sku in PADDING_SKU_TOKENS
            or upper_sku.startswith("EMPTY_")
            or upper_sku.startswith("PAD_")
        )


@dataclass(frozen=True)
class MicroBatchSlice:
    """Deterministic ordered slice of canonicalized search impressions."""

    slice_index: int
    total_slices: int
    records: tuple[DepotSearchImpression, ...]
    slice_digest: str
    depot_counts: dict[str, int] = field(default_factory=dict)

    @property
    def active_count(self) -> int:
        return sum(1 for item in self.records if not item.effective_padding())

    @property
    def padded_count(self) -> int:
        return sum(1 for item in self.records if item.effective_padding())


@dataclass(frozen=True)
class IngestReport:
    """Summary of an intake and micro-batch slicing cycle."""

    accepted_records: tuple[DepotSearchImpression, ...]
    quarantined_records: tuple[DepotSearchImpression, ...]
    slices: tuple[MicroBatchSlice, ...]
    total_raw: int
    dedup_dropped: int
    padding_marked: int
    future_blocked: int
    depot_histogram: dict[str, int]
