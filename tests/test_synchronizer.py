"""Unit tests for the Binance BookSynchronizer protocol state machine."""

from decimal import Decimal

from lob_research.book import (
    BookSynchronizer,
    DepthSnapshot,
    DepthUpdate,
    PriceLevel,
    SyncState,
)


def _snap(last_update_id: int, bid: str = "100", ask: str = "101") -> DepthSnapshot:
    return DepthSnapshot(
        symbol="BTCUSDT",
        last_update_id=last_update_id,
        bids=(PriceLevel(Decimal(bid), Decimal(5)),),
        asks=(PriceLevel(Decimal(ask), Decimal(5)),),
    )


def _upd(
    u_first: int,
    u_final: int,
    *,
    bids: tuple[tuple[str, str], ...] = (),
    asks: tuple[tuple[str, str], ...] = (),
    ts: int = 1000,
) -> DepthUpdate:
    return DepthUpdate(
        symbol="BTCUSDT",
        event_time_ms=ts,
        first_update_id=u_first,
        final_update_id=u_final,
        bids=tuple(PriceLevel(Decimal(p), Decimal(q)) for p, q in bids),
        asks=tuple(PriceLevel(Decimal(p), Decimal(q)) for p, q in asks),
    )


def test_standard_buffer_bridge_and_continuous_sync() -> None:
    sync = BookSynchronizer("BTCUSDT")

    # Buffer stale event (u <= 100), bridging event (99..103 contains 101), and next event (104..106)
    assert sync.on_depth_update(_upd(95, 98, bids=(("99", "2"),))).state == SyncState.BUFFERING
    assert sync.on_depth_update(_upd(99, 103, bids=(("100.5", "4"),))).state == SyncState.BUFFERING
    assert sync.on_depth_update(_upd(104, 106, asks=(("101", "8"),))).state == SyncState.BUFFERING

    res = sync.on_snapshot(_snap(100))
    assert res.state == SyncState.SYNCED
    assert res.dropped_stale_count == 1
    assert res.applied_count == 2
    assert sync.book.last_update_id == 106
    assert sync.book.best_bid == PriceLevel(Decimal("100.5"), Decimal(4))
    assert sync.book.best_ask == PriceLevel(Decimal(101), Decimal(8))

    # Duplicate/stale event while SYNCED is ignored cleanly
    dup = sync.on_depth_update(_upd(104, 106))
    assert dup.state == SyncState.SYNCED
    assert dup.dropped_stale_count == 1
    assert sync.metrics.updates_dropped_stale == 2


def test_stale_snapshot_triggers_refetch_without_losing_ws_buffer() -> None:
    sync = BookSynchronizer("BTCUSDT")
    sync.on_depth_update(_upd(105, 108, bids=(("100.2", "3"),)))
    sync.on_depth_update(_upd(109, 112, asks=(("100.8", "6"),)))

    # Snapshot lastUpdateId=100 is strictly older than earliest buffered U=105
    stale_res = sync.on_snapshot(_snap(100))
    assert stale_res.state == SyncState.NEED_SNAPSHOT_REFETCH
    assert stale_res.needs_snapshot is True
    assert sync.metrics.snapshot_refetches == 1

    # More WS updates arrive while refetching
    sync.on_depth_update(_upd(113, 115))

    # Fresher snapshot with lastUpdateId=110 bridges cleanly into buffered [109..112]
    ok_res = sync.on_snapshot(_snap(110))
    assert ok_res.state == SyncState.SYNCED
    assert ok_res.dropped_stale_count == 1
    assert ok_res.applied_count == 2
    assert sync.book.last_update_id == 115


def test_snapshot_newer_than_buffer_waits_for_bridge_event() -> None:
    sync = BookSynchronizer("BTCUSDT")
    sync.on_depth_update(_upd(90, 95))
    sync.on_depth_update(_upd(96, 100))

    res = sync.on_snapshot(_snap(105))
    assert res.state == SyncState.WAIT_BRIDGE
    assert res.dropped_stale_count == 2

    # Still stale WS message
    assert sync.on_depth_update(_upd(101, 104)).dropped_stale_count == 1
    assert sync.state == SyncState.WAIT_BRIDGE

    # Bridging message contains 106
    bridge_res = sync.on_depth_update(_upd(105, 107, bids=(("100.1", "7"),)))
    assert bridge_res.state == SyncState.SYNCED
    assert bridge_res.applied_count == 1
    assert sync.book.last_update_id == 107


def test_sequence_gap_mid_stream_transitions_to_desynced_and_resets() -> None:
    sync = BookSynchronizer("BTCUSDT")
    sync.on_snapshot(_snap(100))
    assert sync.on_depth_update(_upd(101, 103)).state == SyncState.SYNCED

    # Gap: expected U=104, got U=105
    gap_res = sync.on_depth_update(_upd(105, 108))
    assert gap_res.state == SyncState.DESYNCED
    assert gap_res.needs_resync is True
    assert sync.metrics.gap_count == 1

    # Reset and recover
    sync.reset()
    assert sync.state == SyncState.BUFFERING
    sync.on_depth_update(_upd(200, 205))
    recover_res = sync.on_snapshot(_snap(202))
    assert recover_res.state == SyncState.SYNCED
    assert sync.book.last_update_id == 205


def test_crossed_book_during_update_transitions_to_desynced() -> None:
    sync = BookSynchronizer("BTCUSDT")
    sync.on_snapshot(_snap(100, bid="100", ask="101"))
    res = sync.on_depth_update(_upd(101, 101, bids=(("102", "1"),)))
    assert res.state == SyncState.DESYNCED
    assert res.needs_resync is True
    assert sync.metrics.invariant_errors == 1
