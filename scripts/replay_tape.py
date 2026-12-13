"""CLI script to replay recorded `.jsonl.zst` raw market tapes and audit sync quality."""

import argparse
import sys

from lob_research.book import ReplayedBookUpdate, TapeReplayer
from lob_research.config import load_settings
from lob_research.ingestion import TapeReader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replay raw Binance tapes through BookSynchronizer and audit integrity."
    )
    parser.add_argument(
        "--config",
        default="config/settings.toml",
        help="Path to TOML configuration file (default: config/settings.toml)",
    )
    parser.add_argument(
        "--symbol",
        default=None,
        help="Optional single symbol to replay (defaults to all symbols in config)",
    )
    return parser.parse_args()


def replay_symbol(raw_dir: str, symbol: str) -> None:
    reader = TapeReader.for_symbol(raw_dir, symbol)
    if not reader.paths:
        print(f"{symbol}: no raw tape files found under {raw_dir}/{symbol}")
        return

    replayer = TapeReplayer(symbol, snapshot_depth=5)
    last_state = None
    for item in replayer.replay(reader.iter_records()):
        if isinstance(item, ReplayedBookUpdate):
            last_state = item.state

    summary = replayer.summary
    duration_s = 0.0
    if summary.first_received_at_ns is not None and summary.last_received_at_ns is not None:
        duration_s = (summary.last_received_at_ns - summary.first_received_at_ns) / 1e9

    print(f"=== {symbol} Replay Audit ({len(reader.paths)} file(s), {duration_s:.1f}s) ===")
    print(f"  total_records         : {summary.total_records}")
    print(f"  snapshots             : {summary.snapshots}")
    print(f"  depth_events          : {summary.depth_events}")
    print(f"  updates_applied       : {summary.updates_applied}")
    print(f"  updates_dropped_stale : {summary.updates_dropped_stale}")
    print(f"  snapshot_refetches    : {summary.snapshot_refetches}")
    print(f"  trade_events          : {summary.trade_events}")
    print(
        f"  trade_events_synced   : {summary.trade_events_synced} "
        f"({summary.synced_trade_ratio * 100:.2f}%)"
    )
    print(f"  gap_count             : {summary.gap_count}")
    print(f"  invariant_errors      : {summary.invariant_errors}")
    print(f"  resync_count          : {summary.resync_count}")

    if last_state is not None:
        print("  final top-3 bids      :", [(str(lvl.price), str(lvl.qty)) for lvl in last_state.bids[:3]])
        print("  final top-3 asks      :", [(str(lvl.price), str(lvl.qty)) for lvl in last_state.asks[:3]])


def main() -> int:
    args = parse_args()
    settings = load_settings(args.config)
    symbols = (args.symbol.upper(),) if args.symbol else settings.market.symbols
    for symbol in symbols:
        replay_symbol(str(settings.storage.raw_dir), symbol)
    return 0


if __name__ == "__main__":
    sys.exit(main())
