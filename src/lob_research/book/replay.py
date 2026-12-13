"""Deterministic offline tape replayer and synchronization quality auditor."""

from collections.abc import Iterator
from dataclasses import dataclass

from lob_research.book.events import (
    DepthUpdate,
    TradeEvent,
    parse_depth_snapshot,
    parse_depth_update,
    parse_trade_event,
)
from lob_research.book.order_book import L2State
from lob_research.book.synchronizer import BookSynchronizer, SyncState
from lob_research.ingestion.storage import RawTapeRecord, TapeReader


@dataclass(frozen=True, slots=True)
class ReplayedBookUpdate:
    """Emitted when the order book is synchronized and updated."""

    received_at_ns: int
    update: DepthUpdate | None
    state: L2State


@dataclass(frozen=True, slots=True)
class ReplayedTrade:
    """Emitted for every trade event on the tape, tagged with sync status."""

    received_at_ns: int
    trade: TradeEvent
    is_book_synced: bool
    book_state: L2State | None


@dataclass(frozen=True, slots=True)
class ReplayedBoundary:
    """Emitted whenever book continuity resets (disconnect, gap, or resync)."""

    received_at_ns: int
    reason: str


ReplayItem = ReplayedBookUpdate | ReplayedTrade | ReplayedBoundary


@dataclass(slots=True)
class ReplaySummary:
    """Audit metrics summarizing synchronization health over a recorded tape."""

    symbol: str
    total_records: int = 0
    depth_events: int = 0
    trade_events: int = 0
    trade_events_synced: int = 0
    snapshots: int = 0
    sync_markers: int = 0
    updates_applied: int = 0
    updates_dropped_stale: int = 0
    snapshot_refetches: int = 0
    gap_count: int = 0
    invariant_errors: int = 0
    resync_count: int = 0
    first_received_at_ns: int | None = None
    last_received_at_ns: int | None = None

    @property
    def synced_trade_ratio(self) -> float:
        """Fraction of trades observed while the local book was synchronized."""
        if self.trade_events == 0:
            return 1.0
        return self.trade_events_synced / self.trade_events


class TapeReplayer:
    """Replays RawTapeRecord streams through BookSynchronizer for one symbol."""

    def __init__(self, symbol: str, *, snapshot_depth: int = 10) -> None:
        self.symbol = symbol.upper()
        self.snapshot_depth = snapshot_depth
        self.synchronizer = BookSynchronizer(self.symbol)
        self.summary = ReplaySummary(symbol=self.symbol)

    def replay(self, records: Iterator[RawTapeRecord]) -> Iterator[ReplayItem]:
        """Consume raw tape records and yield reconstructed book/trade/boundary events."""
        for record in records:
            if record.symbol != self.symbol:
                continue

            self.summary.total_records += 1
            if self.summary.first_received_at_ns is None:
                self.summary.first_received_at_ns = record.received_at_ns
            self.summary.last_received_at_ns = record.received_at_ns

            if record.record_type == "ws_depth":
                yield from self._handle_depth(record)
            elif record.record_type == "rest_snapshot":
                yield from self._handle_snapshot(record)
            elif record.record_type == "ws_trade":
                yield self._handle_trade(record)
            elif record.record_type == "sync_marker":
                yield from self._handle_marker(record)

        self._sync_metrics_into_summary()

    def _handle_depth(self, record: RawTapeRecord) -> Iterator[ReplayItem]:
        self.summary.depth_events += 1
        update = parse_depth_update(record.payload, received_at_ns=record.received_at_ns)
        res = self.synchronizer.on_depth_update(update)

        if res.needs_resync:
            self.summary.resync_count += 1
            self.synchronizer.reset()
            yield ReplayedBoundary(
                received_at_ns=record.received_at_ns,
                reason=res.reason or "depth_desync",
            )
            return

        if res.state == SyncState.SYNCED and res.applied_count > 0:
            yield ReplayedBookUpdate(
                received_at_ns=record.received_at_ns,
                update=update,
                state=self.synchronizer.book.snapshot_state(self.snapshot_depth),
            )

    def _handle_snapshot(self, record: RawTapeRecord) -> Iterator[ReplayItem]:
        self.summary.snapshots += 1
        snapshot = parse_depth_snapshot(
            self.symbol,
            record.payload,
            received_at_ns=record.received_at_ns,
        )
        if self.synchronizer.state == SyncState.DESYNCED:
            self.synchronizer.reset()
        res = self.synchronizer.on_snapshot(snapshot)

        if res.needs_resync:
            self.summary.resync_count += 1
            self.synchronizer.reset()
            yield ReplayedBoundary(
                received_at_ns=record.received_at_ns,
                reason=res.reason or "snapshot_desync",
            )
            return

        if res.state == SyncState.SYNCED:
            yield ReplayedBookUpdate(
                received_at_ns=record.received_at_ns,
                update=None,
                state=self.synchronizer.book.snapshot_state(self.snapshot_depth),
            )

    def _handle_trade(self, record: RawTapeRecord) -> ReplayedTrade:
        self.summary.trade_events += 1
        trade = parse_trade_event(record.payload, received_at_ns=record.received_at_ns)
        synced = self.synchronizer.state == SyncState.SYNCED
        if synced:
            self.summary.trade_events_synced += 1
            book_state = self.synchronizer.book.snapshot_state(self.snapshot_depth)
        else:
            book_state = None
        return ReplayedTrade(
            received_at_ns=record.received_at_ns,
            trade=trade,
            is_book_synced=synced,
            book_state=book_state,
        )

    def _handle_marker(self, record: RawTapeRecord) -> Iterator[ReplayItem]:
        self.summary.sync_markers += 1
        reason = str(record.payload.get("reason", "sync_marker"))
        if reason in {"ws_disconnect", "desync_resync", "session_start"}:
            if self.synchronizer.state != SyncState.BUFFERING:
                self.synchronizer.reset()
            yield ReplayedBoundary(received_at_ns=record.received_at_ns, reason=reason)

    def _sync_metrics_into_summary(self) -> None:
        m = self.synchronizer.metrics
        self.summary.updates_applied = m.updates_applied
        self.summary.updates_dropped_stale = m.updates_dropped_stale
        self.summary.snapshot_refetches = m.snapshot_refetches
        self.summary.gap_count = m.gap_count
        self.summary.invariant_errors = m.invariant_errors


def audit_tape(reader: TapeReader, symbol: str) -> ReplaySummary:
    """Replay an entire TapeReader stream and return synchronization audit metrics."""
    replayer = TapeReplayer(symbol)
    for _ in replayer.replay(reader.iter_records()):
        pass
    return replayer.summary
