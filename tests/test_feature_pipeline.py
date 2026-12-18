"""Unit tests for causal grid aggregation, segment isolation, and Parquet build."""

from decimal import Decimal
from pathlib import Path

import polars as pl
import pytest

from lob_research.book import (
    L2State,
    PriceLevel,
    ReplayedBookUpdate,
    ReplayedBoundary,
    ReplayedTrade,
    TradeEvent,
)
from lob_research.features import (
    add_rolling_features,
    build_feature_dataset,
    replay_to_grid_dataframe,
)
from lob_research.ingestion import RawTapeRecord, TapeWriter


def _l2(uid: int, bid: str, bqty: str, ask: str, aqty: str) -> L2State:
    return L2State(
        symbol="BTCUSDT",
        last_update_id=uid,
        event_time_ms=1000,
        bids=(PriceLevel(Decimal(bid), Decimal(bqty)),),
        asks=(PriceLevel(Decimal(ask), Decimal(aqty)),),
    )


def test_grid_causality_and_boundary_reset() -> None:
    ns = 1_000_000  # 1ms in ns
    items = iter(
        [
            # Segment 0: bucket 1100ms
            ReplayedBookUpdate(1005 * ns, None, _l2(1, "100.0", "10", "101.0", "10")),
            ReplayedBookUpdate(1050 * ns, None, _l2(2, "100.0", "14", "101.0", "8")),
            ReplayedTrade(
                1060 * ns,
                TradeEvent("BTCUSDT", 1060, 1060, 1, Decimal("101.0"), Decimal(2), False),
                True,
                _l2(2, "100.0", "14", "101.0", "8"),
            ),
            # Quiet bucket 1200ms, then update at 1210ms -> bucket 1300ms
            ReplayedBookUpdate(1210 * ns, None, _l2(3, "100.0", "16", "101.0", "8")),
            # Resync boundary! Must isolate segment 1 from segment 0
            ReplayedBoundary(1250 * ns, "Sequence gap"),
            # Segment 1: jump in quote sizes must NOT generate OFI from segment 0
            ReplayedBookUpdate(1320 * ns, None, _l2(10, "100.0", "50", "101.0", "50")),
        ]
    )

    df = replay_to_grid_dataframe("BTCUSDT", items, grid_ms=100)
    rolled = add_rolling_features(df, grid_ms=100)

    assert rolled["ts_ms"].to_list() == [1100, 1200, 1300, 1400]
    assert rolled["segment_id"].to_list() == [0, 0, 0, 1]

    # Segment 0 bucket 1100ms: bid +4, ask -2 => ofi_l1 = +6, buy_vol = 2
    assert rolled[0, "ofi_l1"] == pytest.approx(6.0)
    assert rolled[0, "buy_volume"] == pytest.approx(2.0)
    # Quiet bucket 1200ms: zero flow, forward-filled book state
    assert rolled[1, "ofi_l1"] == pytest.approx(0.0)
    assert rolled[1, "bid_qty_l1"] == pytest.approx(14.0)
    # Segment 0 bucket 1300ms: bid +2 => ofi_l1 = +2, cumulative 1s OFI = 8
    assert rolled[2, "ofi_l1"] == pytest.approx(2.0)
    assert rolled[2, "ofi_l1_1s"] == pytest.approx(8.0)

    # Segment 1 bucket 1400ms: fresh post-snapshot state has 0 OFI and isolated rolling sum!
    assert rolled[3, "ofi_l1"] == pytest.approx(0.0)
    assert rolled[3, "ofi_l1_1s"] == pytest.approx(0.0)
    assert rolled[3, "ret_1step_bps"] is None


def test_build_feature_dataset_writes_parquet(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    t0 = 1_700_000_000_000_000_000

    with TapeWriter(raw_dir) as writer:
        writer.write(
            RawTapeRecord(
                "ws_depth",
                "LINKUSDT",
                t0,
                {
                    "e": "depthUpdate",
                    "E": 1700000000000,
                    "s": "LINKUSDT",
                    "U": 99,
                    "u": 102,
                    "b": [["10.0", "100"]],
                    "a": [["10.1", "80"]],
                },
            )
        )
        writer.write(
            RawTapeRecord(
                "rest_snapshot",
                "LINKUSDT",
                t0 + 10_000_000,
                {"lastUpdateId": 100, "bids": [["9.9", "50"]], "asks": [["10.2", "50"]]},
            )
        )
        writer.write(
            RawTapeRecord(
                "ws_depth",
                "LINKUSDT",
                t0 + 150_000_000,
                {
                    "e": "depthUpdate",
                    "E": 1700000000150,
                    "s": "LINKUSDT",
                    "U": 103,
                    "u": 105,
                    "b": [["10.0", "125"]],
                    "a": [["10.1", "60"]],
                },
            )
        )

    df, out_path = build_feature_dataset(raw_dir, proc_dir, "LINKUSDT", grid_ms=100)
    assert out_path.exists()
    loaded = pl.read_parquet(out_path)
    assert loaded.height == df.height
    assert loaded.height >= 2
    assert "ofi_l1_1s_norm" in loaded.columns
    assert "microprice_diff_bps" in loaded.columns
