"""Unit tests for Binance event parsing and L2 OrderBook state machine."""

from decimal import Decimal

import pytest

from lob_research.book import (
    BookInvariantError,
    DepthSnapshot,
    DepthUpdate,
    OrderBook,
    PriceLevel,
    SequenceGapError,
    parse_depth_snapshot,
    parse_depth_update,
    parse_trade_event,
)


def test_parse_combined_stream_depth_and_trade() -> None:
    depth_payload = {
        "stream": "btcusdt@depth@100ms",
        "data": {
            "e": "depthUpdate",
            "E": 1700000000100,
            "s": "BTCUSDT",
            "U": 101,
            "u": 105,
            "b": [["50000.00", "1.50"], ["49999.00", "0.00000000"]],
            "a": [["50001.00", "2.25"]],
        },
    }
    update = parse_depth_update(depth_payload, received_at_ns=1234)
    assert update.symbol == "BTCUSDT"
    assert update.first_update_id == 101
    assert update.final_update_id == 105
    assert update.bids[0] == PriceLevel(Decimal("50000.00"), Decimal("1.50"))
    assert update.received_at_ns == 1234

    trade_payload = {
        "e": "trade",
        "E": 1700000000200,
        "s": "BTCUSDT",
        "t": 999,
        "p": "50000.50",
        "q": "0.25",
        "T": 1700000000199,
        "m": True,
    }
    trade = parse_trade_event(trade_payload)
    assert trade.aggressor_side == "SELL"
    assert trade.signed_qty == Decimal("-0.25")


def test_parse_rest_snapshot() -> None:
    raw = {
        "lastUpdateId": 500,
        "bids": [["100.10", "5.0"], ["100.00", "10.0"]],
        "asks": [["100.20", "4.0"], ["100.30", "8.0"]],
    }
    snap = parse_depth_snapshot("linkusdt", raw)
    assert snap.symbol == "LINKUSDT"
    assert snap.last_update_id == 500
    assert len(snap.bids) == 2
    assert len(snap.asks) == 2


def test_order_book_updates_deletes_and_top_levels() -> None:
    book = OrderBook("BTCUSDT")
    book.apply_snapshot(
        DepthSnapshot(
            symbol="BTCUSDT",
            last_update_id=100,
            bids=(
                PriceLevel(Decimal("100.0"), Decimal("3.0")),
                PriceLevel(Decimal("99.5"), Decimal("5.0")),
            ),
            asks=(
                PriceLevel(Decimal("100.5"), Decimal("2.0")),
                PriceLevel(Decimal("101.0"), Decimal("4.0")),
            ),
        )
    )

    assert book.best_bid == PriceLevel(Decimal("100.0"), Decimal("3.0"))
    assert book.best_ask == PriceLevel(Decimal("100.5"), Decimal("2.0"))
    assert book.mid_price == Decimal("100.25")
    assert book.spread == Decimal("0.5")

    # Apply update: delete 100.00 (formatted differently as "100.00"), add 100.2, delete unseen ask
    book.apply_update(
        DepthUpdate(
            symbol="BTCUSDT",
            event_time_ms=1000,
            first_update_id=101,
            final_update_id=103,
            bids=(
                PriceLevel(Decimal("100.00"), Decimal(0)),
                PriceLevel(Decimal("100.2"), Decimal("1.5")),
            ),
            asks=(
                PriceLevel(Decimal("105.0"), Decimal(0)),
                PriceLevel(Decimal("100.5"), Decimal("6.0")),
            ),
        )
    )

    assert book.best_bid == PriceLevel(Decimal("100.2"), Decimal("1.5"))
    assert book.best_ask == PriceLevel(Decimal("100.5"), Decimal("6.0"))
    assert book.spread == Decimal("0.3")
    state = book.snapshot_state(depth=2)
    assert state.bids == (
        PriceLevel(Decimal("100.2"), Decimal("1.5")),
        PriceLevel(Decimal("99.5"), Decimal("5.0")),
    )


def test_order_book_rejects_sequence_gap_and_crossed_book() -> None:
    book = OrderBook("BTCUSDT")
    book.apply_snapshot(
        DepthSnapshot(
            symbol="BTCUSDT",
            last_update_id=100,
            bids=(PriceLevel(Decimal(100), Decimal(1)),),
            asks=(PriceLevel(Decimal(101), Decimal(1)),),
        )
    )

    with pytest.raises(SequenceGapError):
        book.apply_update(
            DepthUpdate(
                symbol="BTCUSDT",
                event_time_ms=1000,
                first_update_id=102,  # missing 101
                final_update_id=104,
                bids=(),
                asks=(),
            )
        )

    with pytest.raises(BookInvariantError):
        book.apply_update(
            DepthUpdate(
                symbol="BTCUSDT",
                event_time_ms=1001,
                first_update_id=101,
                final_update_id=101,
                bids=(PriceLevel(Decimal("101.5"), Decimal(2)),),
                asks=(),
            )
        )
