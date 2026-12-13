"""Tests for Zstd raw tape storage and deterministic offline replay."""

from decimal import Decimal
from pathlib import Path

from lob_research.book import (
    PriceLevel,
    ReplayedBookUpdate,
    ReplayedBoundary,
    ReplayedTrade,
    TapeReplayer,
    audit_tape,
)
from lob_research.ingestion import RawTapeRecord, TapeReader, TapeWriter


def _depth_msg(symbol: str, u_first: int, u_final: int, bid: str, ask: str) -> dict:
    return {
        "stream": f"{symbol.lower()}@depth@100ms",
        "data": {
            "e": "depthUpdate",
            "E": 1700000000100,
            "s": symbol,
            "U": u_first,
            "u": u_final,
            "b": [[bid, "3.0"]],
            "a": [[ask, "4.0"]],
        },
    }


def _trade_msg(symbol: str, trade_id: int, price: str, qty: str) -> dict:
    return {
        "stream": f"{symbol.lower()}@trade",
        "data": {
            "e": "trade",
            "E": 1700000000200,
            "s": symbol,
            "t": trade_id,
            "p": price,
            "q": qty,
            "T": 1700000000199,
            "m": False,
        },
    }


def test_tape_writer_rotates_by_hour_and_appends_cleanly(tmp_path: Path) -> None:
    ns_hour1 = 1_700_000_000_000_000_000  # 2023-11-14 22:13:20 UTC
    ns_hour2 = ns_hour1 + 3600 * 1_000_000_000

    with TapeWriter(tmp_path) as writer:
        writer.write(RawTapeRecord("ws_trade", "BTCUSDT", ns_hour1, _trade_msg("BTCUSDT", 1, "100", "1")))
        writer.write(RawTapeRecord("ws_trade", "BTCUSDT", ns_hour2, _trade_msg("BTCUSDT", 2, "101", "2")))

    # Re-open and append to hour2 in a second session
    with TapeWriter(tmp_path) as writer:
        writer.write(
            RawTapeRecord("ws_trade", "BTCUSDT", ns_hour2 + 1000, _trade_msg("BTCUSDT", 3, "102", "3"))
        )

    reader = TapeReader.for_symbol(tmp_path, "BTCUSDT")
    assert len(reader.paths) == 2
    records = list(reader.iter_records())
    assert [r.payload["data"]["t"] for r in records] == [1, 2, 3]


def test_offline_replayer_tracks_sync_trades_and_gap_boundaries(tmp_path: Path) -> None:
    t0 = 1_700_000_000_000_000_000

    with TapeWriter(tmp_path) as writer:
        # Trade before sync completes -> is_book_synced=False
        writer.write(RawTapeRecord("ws_trade", "BTCUSDT", t0, _trade_msg("BTCUSDT", 1, "100.0", "0.5")))
        writer.write(RawTapeRecord("ws_depth", "BTCUSDT", t0 + 1, _depth_msg("BTCUSDT", 99, 102, "100.1", "101.0")))
        writer.write(
            RawTapeRecord(
                "rest_snapshot",
                "BTCUSDT",
                t0 + 2,
                {"lastUpdateId": 100, "bids": [["100.0", "2.0"]], "asks": [["101.0", "2.0"]]},
            )
        )
        writer.write(RawTapeRecord("ws_trade", "BTCUSDT", t0 + 3, _trade_msg("BTCUSDT", 2, "100.5", "1.0")))
        # Sequence gap: expected U=103, got U=105 -> emits boundary and resets
        writer.write(RawTapeRecord("ws_depth", "BTCUSDT", t0 + 4, _depth_msg("BTCUSDT", 105, 106, "100.2", "101.0")))
        # Recover after gap
        writer.write(RawTapeRecord("ws_depth", "BTCUSDT", t0 + 5, _depth_msg("BTCUSDT", 200, 203, "100.3", "101.0")))
        writer.write(
            RawTapeRecord(
                "rest_snapshot",
                "BTCUSDT",
                t0 + 6,
                {"lastUpdateId": 201, "bids": [["100.0", "2.0"]], "asks": [["101.0", "2.0"]]},
            )
        )

    reader = TapeReader.for_symbol(tmp_path, "BTCUSDT")
    replayer = TapeReplayer("BTCUSDT")
    items = list(replayer.replay(reader.iter_records()))

    trades = [i for i in items if isinstance(i, ReplayedTrade)]
    boundaries = [i for i in items if isinstance(i, ReplayedBoundary)]
    book_updates = [i for i in items if isinstance(i, ReplayedBookUpdate)]

    assert [t.is_book_synced for t in trades] == [False, True]
    assert len(boundaries) == 1
    assert "Sequence gap" in boundaries[0].reason
    assert book_updates[-1].state.bids[0] == PriceLevel(Decimal("100.3"), Decimal(3))

    summary = audit_tape(reader, "BTCUSDT")
    assert summary.trade_events == 2
    assert summary.trade_events_synced == 1
    assert summary.gap_count == 1
    assert summary.resync_count == 1
    assert summary.updates_applied == 2
