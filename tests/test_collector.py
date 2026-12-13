"""Async tests for BinanceCollector sync, stale-snapshot retry, and gap resync."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path

from lob_research.book import PriceLevel, SyncState, TapeReplayer
from lob_research.config import MarketConfig, Settings, StorageConfig, StreamConfig
from lob_research.ingestion import (
    BinanceCollector,
    TapeReader,
    TapeWriter,
    build_combined_stream_url,
)


class FakeWebSocket:
    """In-memory WebSocket feed that yields queued messages then blocks until closed."""

    def __init__(self, messages: list[dict], *, step_delay_s: float = 0.01) -> None:
        self._messages = list(messages)
        self._step_delay_s = step_delay_s
        self._idx = 0

    async def recv(self) -> str:
        if self._idx < len(self._messages):
            msg = self._messages[self._idx]
            self._idx += 1
            await asyncio.sleep(self._step_delay_s)
            return json.dumps(msg)
        await asyncio.sleep(10.0)
        return ""


def _make_settings(tmp_path: Path, symbols: tuple[str, ...] = ("BTCUSDT", "LINKUSDT")) -> Settings:
    return Settings(
        market=MarketConfig(
            exchange="binance_spot",
            rest_base_url="https://api.binance.com",
            ws_base_url="wss://stream.binance.com:9443",
            symbols=symbols,
        ),
        stream=StreamConfig(depth_update_speed="100ms", snapshot_limit=1000),
        storage=StorageConfig(raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed"),
    )


def _ws_depth(symbol: str, u_first: int, u_final: int, bid: str, ask: str) -> dict:
    return {
        "stream": f"{symbol.lower()}@depth@100ms",
        "data": {
            "e": "depthUpdate",
            "E": 1700000000100,
            "s": symbol,
            "U": u_first,
            "u": u_final,
            "b": [[bid, "5.0"]],
            "a": [[ask, "6.0"]],
        },
    }


def _ws_trade(symbol: str, trade_id: int) -> dict:
    return {
        "stream": f"{symbol.lower()}@trade",
        "data": {
            "e": "trade",
            "E": 1700000000200,
            "s": symbol,
            "t": trade_id,
            "p": "100.5",
            "q": "0.1",
            "T": 1700000000199,
            "m": True,
        },
    }


def test_build_combined_stream_url() -> None:
    url = build_combined_stream_url(
        "wss://stream.binance.com:9443/",
        ("BTCUSDT", "LINKUSDT"),
        depth_update_speed="100ms",
    )
    assert (
        url
        == "wss://stream.binance.com:9443/stream?streams="
        "btcusdt@depth@100ms/btcusdt@trade/linkusdt@depth@100ms/linkusdt@trade"
    )


async def test_collector_syncs_and_replays_identical_book_state(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, ("BTCUSDT", "LINKUSDT"))
    ws_messages = [
        _ws_depth("BTCUSDT", 99, 102, "50000.0", "50001.0"),
        _ws_depth("LINKUSDT", 499, 502, "15.00", "15.05"),
        _ws_trade("BTCUSDT", 1),
        _ws_depth("BTCUSDT", 103, 105, "50000.5", "50001.0"),
        _ws_depth("LINKUSDT", 503, 504, "15.01", "15.05"),
    ]

    snapshots = {
        "BTCUSDT": {"lastUpdateId": 100, "bids": [["49999.0", "1.0"]], "asks": [["50002.0", "1.0"]]},
        "LINKUSDT": {"lastUpdateId": 500, "bids": [["14.99", "10.0"]], "asks": [["15.06", "10.0"]]},
    }

    async def fake_snapshot(symbol: str) -> dict:
        return snapshots[symbol]

    @asynccontextmanager
    async def fake_ws_connect(_: str) -> AsyncIterator[FakeWebSocket]:
        yield FakeWebSocket(ws_messages, step_delay_s=0.005)

    with TapeWriter(settings.storage.raw_dir) as writer:
        collector = BinanceCollector(
            settings,
            writer,
            snapshot_fetcher=fake_snapshot,
            ws_connect=fake_ws_connect,
            snapshot_initial_delay_s=0.04,
            flush_interval_s=1.0,
        )
        await collector.run(duration_seconds=0.18)

    # Live state check
    btc_sync = collector.synchronizers["BTCUSDT"]
    link_sync = collector.synchronizers["LINKUSDT"]
    assert btc_sync.state == SyncState.SYNCED
    assert link_sync.state == SyncState.SYNCED
    assert btc_sync.book.best_bid == PriceLevel(Decimal("50000.5"), Decimal(5))
    assert link_sync.book.best_bid == PriceLevel(Decimal("15.01"), Decimal(5))

    # Offline replay parity check
    for symbol, live_sync in (("BTCUSDT", btc_sync), ("LINKUSDT", link_sync)):
        replayer = TapeReplayer(symbol)
        reader = TapeReader.for_symbol(settings.storage.raw_dir, symbol)
        for _ in replayer.replay(reader.iter_records()):
            pass
        assert replayer.synchronizer.state == SyncState.SYNCED
        assert replayer.synchronizer.book.last_update_id == live_sync.book.last_update_id
        assert replayer.synchronizer.book.best_bid == live_sync.book.best_bid
        assert replayer.synchronizer.book.best_ask == live_sync.book.best_ask


async def test_collector_retries_stale_snapshot_and_recovers_from_gap(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, ("BTCUSDT",))
    ws_messages = [
        _ws_depth("BTCUSDT", 105, 108, "100.0", "101.0"),
        _ws_depth("BTCUSDT", 109, 111, "100.1", "101.0"),
        # Gap after 111 (expected 112, jumps to 120) -> triggers desync_resync
        _ws_depth("BTCUSDT", 120, 125, "100.2", "101.0"),
        _ws_depth("BTCUSDT", 126, 128, "100.4", "101.0"),
    ]

    snapshot_responses = [
        # 1st snapshot too old for earliest buffered U=105
        {"lastUpdateId": 100, "bids": [["99.0", "1.0"]], "asks": [["102.0", "1.0"]]},
        # 2nd snapshot bridges [105..108]
        {"lastUpdateId": 106, "bids": [["99.0", "1.0"]], "asks": [["102.0", "1.0"]]},
        # 3rd snapshot after gap recovers on [126..128]
        {"lastUpdateId": 127, "bids": [["100.2", "5.0"]], "asks": [["101.0", "6.0"]]},
    ]
    calls = 0

    async def fake_snapshot(_: str) -> dict:
        nonlocal calls
        resp = snapshot_responses[min(calls, len(snapshot_responses) - 1)]
        calls += 1
        return resp

    @asynccontextmanager
    async def fake_ws_connect(_: str) -> AsyncIterator[FakeWebSocket]:
        yield FakeWebSocket(ws_messages, step_delay_s=0.025)

    with TapeWriter(settings.storage.raw_dir) as writer:
        collector = BinanceCollector(
            settings,
            writer,
            snapshot_fetcher=fake_snapshot,
            ws_connect=fake_ws_connect,
            snapshot_initial_delay_s=0.04,
            snapshot_retry_delay_s=0.02,
            flush_interval_s=1.0,
        )
        await collector.run(duration_seconds=0.35)

    sync = collector.synchronizers["BTCUSDT"]
    assert sync.state == SyncState.SYNCED
    assert sync.metrics.snapshot_refetches >= 1
    assert sync.metrics.gap_count == 1
    assert collector.resync_counts["BTCUSDT"] == 1
    assert sync.book.best_bid == PriceLevel(Decimal("100.4"), Decimal(5))
