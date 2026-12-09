"""Unit tests for depot_sku_ingest module."""

from __future__ import annotations

import unittest

from truckpart_rank_norm.depot_sku_ingest import (
    DepotSearchImpression,
    DepotSkuIngestService,
    FutureWindowLeakError,
    IngestBatchConfig,
    IngestValidationError,
)


def _make_imp(
    depot_id: str = "cn_jn_01",
    query_id: str = "Q100",
    slot_idx: int = 0,
    sku_code: str = "WG9725-470001",
    stock_qty: int = 12,
    is_padding: bool = False,
    query_ts: int = 1759999000,
    clicked: int = 1,
    features: tuple[float, ...] = (0.9, 12.0, 0.8, 3.0, 6.2),
) -> DepotSearchImpression:
    return DepotSearchImpression(
        depot_id=depot_id,
        query_id=query_id,
        slot_idx=slot_idx,
        sku_code=sku_code,
        stock_qty=stock_qty,
        is_padding=is_padding,
        query_ts=query_ts,
        clicked=clicked,
        features=features,
    )


class TestDepotSkuIngest(unittest.TestCase):
    def test_canonicalizes_depot_and_sku_codes(self) -> None:
        svc = DepotSkuIngestService()
        report = svc.ingest([_make_imp(depot_id="cn_jn_01", sku_code="wg9725-4700 01")])
        self.assertEqual(len(report.accepted_records), 1)
        rec = report.accepted_records[0]
        self.assertEqual(rec.depot_id, "CN-JN-01")
        self.assertEqual(rec.sku_code, "WG9725470001")
        self.assertFalse(rec.effective_padding())

    def test_future_window_leak_rejected_and_quarantined(self) -> None:
        reject_svc = DepotSkuIngestService(IngestBatchConfig(window_cutoff_ts=1760000000, future_policy="reject"))
        with self.assertRaises(FutureWindowLeakError):
            reject_svc.ingest([_make_imp(query_ts=1760000001)])

        quarantine_svc = DepotSkuIngestService(
            IngestBatchConfig(window_cutoff_ts=1760000000, future_policy="quarantine")
        )
        rep = quarantine_svc.ingest(
            [_make_imp(query_id="Q-OK", query_ts=1759999999), _make_imp(query_id="Q-FUT", query_ts=1760000005)]
        )
        self.assertEqual(rep.future_blocked, 1)
        self.assertEqual(len(rep.accepted_records), 1)
        self.assertEqual(rep.accepted_records[0].query_id, "Q-OK")
        self.assertEqual(len(rep.quarantined_records), 1)

    def test_padding_detected_on_zero_stock_or_empty_sku(self) -> None:
        svc = DepotSkuIngestService()
        rep = svc.ingest(
            [
                _make_imp(slot_idx=0, sku_code="WG9725470001", stock_qty=0, clicked=1),
                _make_imp(slot_idx=1, sku_code="", stock_qty=10, clicked=1),
                _make_imp(slot_idx=2, sku_code="EMPTY_99", stock_qty=5, clicked=0),
            ]
        )
        self.assertEqual(rep.padding_marked, 3)
        for rec in rep.accepted_records:
            self.assertTrue(rec.effective_padding())
            self.assertEqual(rec.clicked, 0)

    def test_canonical_sorting_and_deduplication_across_shuffles(self) -> None:
        svc = DepotSkuIngestService()
        a = _make_imp(depot_id="CN-WH-02", query_id="Q02", slot_idx=1, sku_code="SKU-B")
        b = _make_imp(depot_id="CN-JN-01", query_id="Q01", slot_idx=0, sku_code="SKU-A")
        dup_b = _make_imp(depot_id="CN-JN-01", query_id="Q01", slot_idx=0, sku_code="SKU-A", stock_qty=20)
        rep1 = svc.ingest([a, b, dup_b])
        rep2 = svc.ingest([dup_b, b, a])
        self.assertEqual(rep1.dedup_dropped, 1)
        self.assertEqual(
            [r.canonical_key() for r in rep1.accepted_records],
            [r.canonical_key() for r in rep2.accepted_records],
        )
        self.assertEqual(rep1.accepted_records[0].depot_id, "CN-JN-01")

    def test_micro_batch_slicing_preserves_canonical_digests(self) -> None:
        svc = DepotSkuIngestService(IngestBatchConfig(micro_batch_size=2))
        items = [_make_imp(query_id=f"Q{idx:02d}", slot_idx=idx) for idx in range(5)]
        rep_fwd = svc.ingest(items)
        rep_rev = svc.ingest(list(reversed(items)))
        self.assertEqual(len(rep_fwd.slices), 3)
        self.assertEqual(
            [s.slice_digest for s in rep_fwd.slices],
            [s.slice_digest for s in rep_rev.slices],
        )

    def test_rejects_invalid_feature_dimension_or_slot_index(self) -> None:
        svc = DepotSkuIngestService()
        with self.assertRaises(IngestValidationError):
            svc.ingest([_make_imp(features=(0.5, 1.0))])
        with self.assertRaises(IngestValidationError):
            svc.ingest([_make_imp(slot_idx=-1)])
