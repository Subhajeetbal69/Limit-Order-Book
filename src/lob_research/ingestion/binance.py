"""Async Binance Spot WebSocket + REST collector with live L2 synchronization."""

import asyncio
import json
import logging
import random
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import httpx
import websockets

from lob_research.book.events import (
    parse_depth_snapshot,
    parse_depth_update,
    unwrap_combined_stream,
)
from lob_research.book.synchronizer import BookSynchronizer, SyncState
from lob_research.config import Settings
from lob_research.ingestion.storage import RawTapeRecord, TapeWriter

logger = logging.getLogger(__name__)

SnapshotFetcher = Callable[[str], Awaitable[dict[str, Any]]]
WSConnectFn = Callable[[str], Any]


def build_combined_stream_url(
    ws_base_url: str,
    symbols: tuple[str, ...] | list[str],
    *,
    depth_update_speed: str = "100ms",
) -> str:
    """Build Binance Spot combined WebSocket stream URL for depth + trade feeds."""
    streams: list[str] = []
    for symbol in symbols:
        sym = symbol.lower()
        streams.append(f"{sym}@depth@{depth_update_speed}")
        streams.append(f"{sym}@trade")
    joined = "/".join(streams)
    return f"{ws_base_url.rstrip('/')}/stream?streams={joined}"


@dataclass(frozen=True, slots=True)
class SymbolLiveStatus:
    """Live telemetry snapshot for one symbol."""

    symbol: str
    sync_state: SyncState
    best_bid: str | None
    best_ask: str | None
    spread_bps: float | None
    updates_applied: int
    trades_seen: int
    gap_count: int
    resync_count: int


class BinanceCollector:
    """Streams live Binance Spot depth + trade feeds, records raw tape, and maintains L2 sync."""

    def __init__(
        self,
        settings: Settings,
        tape_writer: TapeWriter,
        *,
        snapshot_fetcher: SnapshotFetcher | None = None,
        ws_connect: WSConnectFn | None = None,
        snapshot_initial_delay_s: float = 0.25,
        snapshot_retry_delay_s: float = 0.25,
        flush_interval_s: float = 5.0,
        reconnect_base_delay_s: float = 1.0,
        reconnect_max_delay_s: float = 30.0,
    ) -> None:
        self.settings = settings
        self.tape_writer = tape_writer
        self._custom_snapshot_fetcher = snapshot_fetcher
        self._ws_connect = ws_connect or self._default_ws_connect
        self.snapshot_initial_delay_s = snapshot_initial_delay_s
        self.snapshot_retry_delay_s = snapshot_retry_delay_s
        self.flush_interval_s = flush_interval_s
        self.reconnect_base_delay_s = reconnect_base_delay_s
        self.reconnect_max_delay_s = reconnect_max_delay_s

        self.symbols = tuple(s.upper() for s in settings.market.symbols)
        self.synchronizers: dict[str, BookSynchronizer] = {
            s: BookSynchronizer(s) for s in self.symbols
        }
        self.trades_seen: dict[str, int] = {s: 0 for s in self.symbols}
        self.resync_counts: dict[str, int] = {s: 0 for s in self.symbols}
        self._snapshot_tasks: dict[str, asyncio.Task[None]] = {}
        self._stop_event = asyncio.Event()
        self._http_client: httpx.AsyncClient | None = None

    def stop(self) -> None:
        """Signal the collector loop to shut down gracefully."""
        self._stop_event.set()

    def get_status(self) -> list[SymbolLiveStatus]:
        """Return current synchronization and top-of-book telemetry for each symbol."""
        statuses: list[SymbolLiveStatus] = []
        for symbol in self.symbols:
            sync = self.synchronizers[symbol]
            bid = sync.book.best_bid
            ask = sync.book.best_ask
            mid = sync.book.mid_price
            spread = sync.book.spread
            spread_bps: float | None = None
            if mid is not None and spread is not None and mid > 0:
                spread_bps = float((spread / mid) * 10_000)

            statuses.append(
                SymbolLiveStatus(
                    symbol=symbol,
                    sync_state=sync.state,
                    best_bid=f"{bid.price} ({bid.qty})" if bid else None,
                    best_ask=f"{ask.price} ({ask.qty})" if ask else None,
                    spread_bps=spread_bps,
                    updates_applied=sync.metrics.updates_applied,
                    trades_seen=self.trades_seen[symbol],
                    gap_count=sync.metrics.gap_count,
                    resync_count=self.resync_counts[symbol],
                )
            )
        return statuses

    async def run(self, duration_seconds: float | None = None) -> None:
        """Run the collector until stop() is called or duration_seconds elapses."""
        self._stop_event.clear()
        url = build_combined_stream_url(
            self.settings.market.ws_base_url,
            self.symbols,
            depth_update_speed=self.settings.stream.depth_update_speed,
        )

        timer_task: asyncio.Task[None] | None = None
        if duration_seconds is not None:
            timer_task = asyncio.create_task(self._stop_after(duration_seconds))

        async with httpx.AsyncClient(
            base_url=self.settings.market.rest_base_url,
            timeout=httpx.Timeout(10.0),
        ) as client:
            self._http_client = client
            flush_task = asyncio.create_task(self._periodic_flush_loop())
            attempt = 0

            try:
                while not self._stop_event.is_set():
                    try:
                        await self._run_single_connection(url)
                        attempt = 0
                    except asyncio.CancelledError:
                        raise
                    except (
                        websockets.WebSocketException,
                        OSError,
                        TimeoutError,
                        json.JSONDecodeError,
                    ) as exc:
                        if self._stop_event.is_set():
                            break
                        attempt += 1
                        self._record_all_markers("ws_disconnect", detail=str(exc))
                        delay = min(
                            self.reconnect_max_delay_s,
                            self.reconnect_base_delay_s * (2 ** min(attempt - 1, 5)),
                        )
                        delay *= 0.8 + 0.4 * random.random()
                        logger.warning(
                            "WebSocket disconnected (%s). Reconnecting in %.2fs...", exc, delay
                        )
                        await self._sleep_or_stop(delay)
            finally:
                if timer_task is not None:
                    timer_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await timer_task
                flush_task.cancel()
                with suppress(asyncio.CancelledError):
                    await flush_task
                await self._cancel_snapshot_tasks()
                self.tape_writer.flush()
                self._http_client = None

    async def _run_single_connection(self, url: str) -> None:
        for sync in self.synchronizers.values():
            sync.reset()
        self._record_all_markers("session_start")

        async with self._ws_connect(url) as ws:
            logger.info("Connected to Binance WebSocket: %s", url)
            for symbol in self.symbols:
                self._ensure_snapshot_task(symbol, delay_s=self.snapshot_initial_delay_s)

            while not self._stop_event.is_set():
                recv_task = asyncio.create_task(ws.recv())
                stop_task = asyncio.create_task(self._stop_event.wait())
                done, pending = await asyncio.wait(
                    {recv_task, stop_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                    with suppress(asyncio.CancelledError):
                        await p

                if stop_task in done and self._stop_event.is_set():
                    break

                raw_msg = recv_task.result()
                received_at_ns = time.time_ns()
                self._handle_ws_message(raw_msg, received_at_ns)

        await self._cancel_snapshot_tasks()

    def _handle_ws_message(self, raw_msg: str | bytes, received_at_ns: int) -> None:
        if isinstance(raw_msg, bytes):
            raw_msg = raw_msg.decode("utf-8")
        payload = json.loads(raw_msg)
        data = unwrap_combined_stream(payload)
        event_type = data.get("e")
        symbol = str(data.get("s", "")).upper()

        if symbol not in self.synchronizers:
            return

        if event_type == "depthUpdate":
            self.tape_writer.write(
                RawTapeRecord(
                    record_type="ws_depth",
                    symbol=symbol,
                    received_at_ns=received_at_ns,
                    payload=payload,
                )
            )
            update = parse_depth_update(payload, received_at_ns=received_at_ns)
            sync = self.synchronizers[symbol]
            res = sync.on_depth_update(update)

            if res.needs_resync:
                self.resync_counts[symbol] += 1
                self.tape_writer.write(
                    RawTapeRecord(
                        record_type="sync_marker",
                        symbol=symbol,
                        received_at_ns=received_at_ns,
                        payload={"reason": "desync_resync", "detail": res.reason},
                    )
                )
                sync.reset()
                self._ensure_snapshot_task(symbol, delay_s=self.snapshot_initial_delay_s)
            elif res.needs_snapshot:
                self._ensure_snapshot_task(symbol, delay_s=self.snapshot_retry_delay_s)

        elif event_type == "trade":
            self.tape_writer.write(
                RawTapeRecord(
                    record_type="ws_trade",
                    symbol=symbol,
                    received_at_ns=received_at_ns,
                    payload=payload,
                )
            )
            self.trades_seen[symbol] += 1

    def _ensure_snapshot_task(self, symbol: str, *, delay_s: float) -> None:
        existing = self._snapshot_tasks.get(symbol)
        if existing is not None and not existing.done():
            return
        self._snapshot_tasks[symbol] = asyncio.create_task(
            self._fetch_and_apply_snapshot(symbol, delay_s=delay_s)
        )

    async def _fetch_and_apply_snapshot(self, symbol: str, *, delay_s: float) -> None:
        try:
            while not self._stop_event.is_set():
                if delay_s > 0:
                    await self._sleep_or_stop(delay_s)
                    if self._stop_event.is_set():
                        return

                sync = self.synchronizers[symbol]
                if sync.state in (SyncState.SYNCED, SyncState.WAIT_BRIDGE):
                    return

                raw_snapshot = await self._fetch_snapshot(symbol)
                received_at_ns = time.time_ns()

                if sync.state == SyncState.DESYNCED:
                    sync.reset()

                self.tape_writer.write(
                    RawTapeRecord(
                        record_type="rest_snapshot",
                        symbol=symbol,
                        received_at_ns=received_at_ns,
                        payload=raw_snapshot,
                    )
                )
                snapshot = parse_depth_snapshot(
                    symbol,
                    raw_snapshot,
                    received_at_ns=received_at_ns,
                )
                res = sync.on_snapshot(snapshot)

                if res.state in (SyncState.SYNCED, SyncState.WAIT_BRIDGE):
                    logger.info(
                        "%s synced (state=%s, lastUpdateId=%s)",
                        symbol,
                        res.state.name,
                        sync.book.last_update_id,
                    )
                    return

                if res.needs_resync:
                    self.resync_counts[symbol] += 1
                    self.tape_writer.write(
                        RawTapeRecord(
                            record_type="sync_marker",
                            symbol=symbol,
                            received_at_ns=received_at_ns,
                            payload={"reason": "desync_resync", "detail": res.reason},
                        )
                    )
                    sync.reset()
                    delay_s = self.snapshot_initial_delay_s
                    continue

                # NEED_SNAPSHOT_REFETCH: keep WS buffer and fetch a fresher snapshot
                delay_s = self.snapshot_retry_delay_s
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, OSError, TimeoutError, ValueError) as exc:
            logger.warning("Snapshot fetch failed for %s: %s", symbol, exc)
            if not self._stop_event.is_set():
                await self._sleep_or_stop(self.snapshot_retry_delay_s)
                if not self._stop_event.is_set():
                    self._snapshot_tasks.pop(symbol, None)
                    self._ensure_snapshot_task(symbol, delay_s=self.snapshot_retry_delay_s)

    async def _fetch_snapshot(self, symbol: str) -> dict[str, Any]:
        if self._custom_snapshot_fetcher is not None:
            return await self._custom_snapshot_fetcher(symbol)
        assert self._http_client is not None
        response = await self._http_client.get(
            "/api/v3/depth",
            params={"symbol": symbol, "limit": self.settings.stream.snapshot_limit},
        )
        response.raise_for_status()
        return response.json()

    async def _cancel_snapshot_tasks(self) -> None:
        tasks = list(self._snapshot_tasks.values())
        self._snapshot_tasks.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task

    async def _periodic_flush_loop(self) -> None:
        while not self._stop_event.is_set():
            await self._sleep_or_stop(self.flush_interval_s)
            if not self._stop_event.is_set():
                self.tape_writer.flush()

    async def _stop_after(self, duration_seconds: float) -> None:
        await self._sleep_or_stop(duration_seconds)
        self.stop()

    async def _sleep_or_stop(self, seconds: float) -> None:
        if seconds <= 0:
            return
        with suppress(TimeoutError):
            await asyncio.wait_for(self._stop_event.wait(), timeout=seconds)

    def _record_all_markers(self, reason: str, detail: str | None = None) -> None:
        now_ns = time.time_ns()
        payload: dict[str, Any] = {"reason": reason}
        if detail is not None:
            payload["detail"] = detail
        for symbol in self.symbols:
            self.tape_writer.write(
                RawTapeRecord(
                    record_type="sync_marker",
                    symbol=symbol,
                    received_at_ns=now_ns,
                    payload=payload,
                )
            )

    @staticmethod
    def _default_ws_connect(url: str) -> Any:
        return websockets.connect(url, ping_interval=20, ping_timeout=20, max_size=2**23)
