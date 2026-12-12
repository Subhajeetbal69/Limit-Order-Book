"""Binance Spot L2 order book synchronization state machine."""

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto

from lob_research.book.events import DepthSnapshot, DepthUpdate
from lob_research.book.order_book import (
    BookInvariantError,
    OrderBook,
    SequenceGapError,
)


class SyncState(Enum):
    """Lifecycle states for synchronizing an L2 order book."""

    BUFFERING = auto()
    NEED_SNAPSHOT_REFETCH = auto()
    WAIT_BRIDGE = auto()
    SYNCED = auto()
    DESYNCED = auto()


@dataclass(frozen=True, slots=True)
class SyncStepResult:
    """Outcome of feeding a snapshot or depthUpdate into BookSynchronizer."""

    state: SyncState
    applied_count: int = 0
    dropped_stale_count: int = 0
    needs_snapshot: bool = False
    needs_resync: bool = False
    reason: str | None = None


@dataclass(slots=True)
class SyncMetrics:
    """Operational diagnostics for auditing tape quality and resync frequency."""

    updates_applied: int = 0
    updates_dropped_stale: int = 0
    snapshots_applied: int = 0
    snapshot_refetches: int = 0
    gap_count: int = 0
    invariant_errors: int = 0


class BookSynchronizer:
    """Synchronizes a local OrderBook using Binance's REST snapshot + WS diff protocol.

    Protocol summary:
    1. Buffer incoming WebSocket depthUpdate events while requesting a REST snapshot.
    2. If the snapshot is older than the earliest buffered event
       (`snapshot.last_update_id + 1 < buffer[0].first_update_id`), keep buffering and
       request a fresher snapshot (`NEED_SNAPSHOT_REFETCH`).
    3. Drop buffered events with `u <= snapshot.last_update_id`.
    4. Bridge the snapshot with the first event satisfying `U <= last_update_id + 1 <= u`.
    5. Enforce strict `U == prev_u + 1` continuity thereafter; any gap transitions to
       `DESYNCED` so callers can log the discontinuity and trigger a clean resync.
    """

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol.upper()
        self.book = OrderBook(self.symbol)
        self.state = SyncState.BUFFERING
        self.metrics = SyncMetrics()
        self._buffer: deque[DepthUpdate] = deque()

    def reset(self) -> None:
        """Clear book state and buffered events to begin a fresh synchronization cycle."""
        self.book.clear()
        self._buffer.clear()
        self.state = SyncState.BUFFERING

    def on_depth_update(self, update: DepthUpdate) -> SyncStepResult:
        """Process one incoming WebSocket depthUpdate event."""
        if update.symbol != self.symbol:
            raise ValueError(f"Symbol mismatch: expected {self.symbol}, got {update.symbol}")

        if self.state in (SyncState.BUFFERING, SyncState.NEED_SNAPSHOT_REFETCH):
            self._buffer.append(update)
            return SyncStepResult(
                state=self.state,
                needs_snapshot=(self.state == SyncState.NEED_SNAPSHOT_REFETCH),
            )

        if self.state == SyncState.WAIT_BRIDGE:
            return self._handle_wait_bridge(update)

        if self.state == SyncState.SYNCED:
            return self._apply_synced_update(update)

        return SyncStepResult(
            state=self.state,
            needs_resync=True,
            reason="Book is desynced; call reset() and resync with a fresh snapshot",
        )

    def on_snapshot(self, snapshot: DepthSnapshot) -> SyncStepResult:
        """Process a REST /api/v3/depth snapshot against any buffered WS updates."""
        if snapshot.symbol != self.symbol:
            raise ValueError(f"Symbol mismatch: expected {self.symbol}, got {snapshot.symbol}")

        if self.state == SyncState.DESYNCED:
            return SyncStepResult(
                state=self.state,
                needs_resync=True,
                reason="Cannot apply snapshot while DESYNCED; call reset() first",
            )

        if not self._buffer:
            self.book.apply_snapshot(snapshot)
            self.metrics.snapshots_applied += 1
            self.state = SyncState.WAIT_BRIDGE
            return SyncStepResult(state=self.state)

        earliest_u = self._buffer[0].first_update_id
        if snapshot.last_update_id + 1 < earliest_u:
            self.state = SyncState.NEED_SNAPSHOT_REFETCH
            self.metrics.snapshot_refetches += 1
            return SyncStepResult(
                state=self.state,
                needs_snapshot=True,
                reason=(
                    f"Snapshot too old (lastUpdateId={snapshot.last_update_id} + 1 < "
                    f"earliest buffered U={earliest_u}); refetch snapshot"
                ),
            )

        remaining: list[DepthUpdate] = []
        dropped = 0
        for ev in self._buffer:
            if ev.final_update_id <= snapshot.last_update_id:
                dropped += 1
            else:
                remaining.append(ev)

        self.metrics.updates_dropped_stale += dropped

        if not remaining:
            self._buffer.clear()
            self.book.apply_snapshot(snapshot)
            self.metrics.snapshots_applied += 1
            self.state = SyncState.WAIT_BRIDGE
            return SyncStepResult(state=self.state, dropped_stale_count=dropped)

        bridge = remaining[0]
        if bridge.first_update_id > snapshot.last_update_id + 1:
            self.state = SyncState.NEED_SNAPSHOT_REFETCH
            self.metrics.snapshot_refetches += 1
            return SyncStepResult(
                state=self.state,
                dropped_stale_count=dropped,
                needs_snapshot=True,
                reason=(
                    f"Snapshot cannot bridge first remaining event "
                    f"(lastUpdateId={snapshot.last_update_id}, bridge U={bridge.first_update_id})"
                ),
            )

        self._buffer.clear()
        self.book.apply_snapshot(snapshot)
        self.metrics.snapshots_applied += 1

        try:
            self.book.apply_update(bridge, is_bridge=True)
        except (SequenceGapError, BookInvariantError) as exc:
            return self._transition_desynced(exc, dropped_stale_count=dropped)

        self.metrics.updates_applied += 1
        self.state = SyncState.SYNCED
        applied = 1

        for ev in remaining[1:]:
            res = self._apply_synced_update(ev)
            applied += res.applied_count
            dropped += res.dropped_stale_count
            if res.needs_resync:
                return SyncStepResult(
                    state=self.state,
                    applied_count=applied,
                    dropped_stale_count=dropped,
                    needs_resync=True,
                    reason=res.reason,
                )

        return SyncStepResult(
            state=self.state,
            applied_count=applied,
            dropped_stale_count=dropped,
        )

    def _handle_wait_bridge(self, update: DepthUpdate) -> SyncStepResult:
        assert self.book.last_update_id is not None
        if update.final_update_id <= self.book.last_update_id:
            self.metrics.updates_dropped_stale += 1
            return SyncStepResult(state=self.state, dropped_stale_count=1)

        try:
            self.book.apply_update(update, is_bridge=True)
        except (SequenceGapError, BookInvariantError) as exc:
            return self._transition_desynced(exc)

        self.metrics.updates_applied += 1
        self.state = SyncState.SYNCED
        return SyncStepResult(state=self.state, applied_count=1)

    def _apply_synced_update(self, update: DepthUpdate) -> SyncStepResult:
        assert self.book.last_update_id is not None
        if update.final_update_id <= self.book.last_update_id:
            self.metrics.updates_dropped_stale += 1
            return SyncStepResult(state=self.state, dropped_stale_count=1)

        try:
            self.book.apply_update(update, is_bridge=False)
        except (SequenceGapError, BookInvariantError) as exc:
            return self._transition_desynced(exc)

        self.metrics.updates_applied += 1
        return SyncStepResult(state=self.state, applied_count=1)

    def _transition_desynced(
        self,
        exc: Exception,
        *,
        dropped_stale_count: int = 0,
    ) -> SyncStepResult:
        if isinstance(exc, SequenceGapError):
            self.metrics.gap_count += 1
        elif isinstance(exc, BookInvariantError):
            self.metrics.invariant_errors += 1
        self.state = SyncState.DESYNCED
        return SyncStepResult(
            state=self.state,
            dropped_stale_count=dropped_stale_count,
            needs_resync=True,
            reason=str(exc),
        )
