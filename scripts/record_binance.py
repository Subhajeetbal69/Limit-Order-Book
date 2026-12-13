"""CLI script to record live Binance Spot depth + trade streams and maintain L2 sync."""

import argparse
import asyncio
import logging
import signal
import sys
from contextlib import suppress

from lob_research.config import load_settings
from lob_research.ingestion import BinanceCollector, TapeWriter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record live Binance Spot order book updates and trades to Zstd tape."
    )
    parser.add_argument(
        "--config",
        default="config/settings.toml",
        help="Path to TOML configuration file (default: config/settings.toml)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional recording duration in seconds (runs until Ctrl+C if omitted)",
    )
    parser.add_argument(
        "--status-interval",
        type=float,
        default=5.0,
        help="Seconds between live status prints (default: 5.0)",
    )
    return parser.parse_args()


async def status_reporter(collector: BinanceCollector, interval_s: float) -> None:
    while True:
        await asyncio.sleep(interval_s)
        for st in collector.get_status():
            spread = f"{st.spread_bps:.2f} bps" if st.spread_bps is not None else "n/a"
            print(
                f"[{st.sync_state.name:<7}] {st.symbol:<8} | "
                f"Bid: {st.best_bid or 'n/a'} | Ask: {st.best_ask or 'n/a'} | "
                f"Spread: {spread} | Updates: {st.updates_applied} | "
                f"Trades: {st.trades_seen} | Gaps: {st.gap_count}",
                flush=True,
            )


async def main_async(args: argparse.Namespace) -> None:
    settings = load_settings(args.config)
    with TapeWriter(settings.storage.raw_dir) as writer:
        collector = BinanceCollector(settings, writer)
        loop = asyncio.get_running_loop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            with suppress(NotImplementedError):
                loop.add_signal_handler(sig, collector.stop)

        reporter = asyncio.create_task(status_reporter(collector, args.status_interval))
        try:
            await collector.run(duration_seconds=args.duration)
        finally:
            reporter.cancel()
            with suppress(asyncio.CancelledError):
                await reporter

        print("\nFinal collector telemetry:")
        for st in collector.get_status():
            print(
                f"  {st.symbol}: state={st.sync_state.name}, updates={st.updates_applied}, "
                f"trades={st.trades_seen}, gaps={st.gap_count}, resyncs={st.resync_count}"
            )


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
