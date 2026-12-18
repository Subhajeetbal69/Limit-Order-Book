"""CLI script to replay raw Binance tapes and build Parquet microstructure datasets."""

import argparse
import sys

from lob_research.config import load_settings
from lob_research.features import build_feature_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build causal microstructure feature Parquet datasets from raw tapes."
    )
    parser.add_argument(
        "--config",
        default="config/settings.toml",
        help="Path to TOML configuration file (default: config/settings.toml)",
    )
    parser.add_argument(
        "--symbol",
        default=None,
        help="Optional single symbol to process (defaults to all symbols in config)",
    )
    parser.add_argument(
        "--grid-ms",
        type=int,
        default=100,
        help="Uniform clock-time sampling grid interval in ms (default: 100)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(args.config)
    symbols = (args.symbol.upper(),) if args.symbol else settings.market.symbols

    for symbol in symbols:
        try:
            df, out_path = build_feature_dataset(
                settings.storage.raw_dir,
                settings.storage.processed_dir,
                symbol,
                grid_ms=args.grid_ms,
            )
        except FileNotFoundError as exc:
            print(f"{symbol}: {exc}")
            continue

        n_rows = df.height
        n_segments = df["segment_id"].n_unique() if n_rows > 0 else 0
        mean_spread = df["spread_bps"].mean() if n_rows > 0 else None
        mean_obi1 = df["obi_l1"].mean() if n_rows > 0 else None
        std_ofi1 = df["ofi_l1"].std() if n_rows > 0 else None
        total_trades = int(df["trade_count"].sum()) if n_rows > 0 else 0

        print(f"=== {symbol} Feature Dataset ({out_path}) ===")
        print(f"  rows ({args.grid_ms}ms grid) : {n_rows}")
        print(f"  segments            : {n_segments}")
        print(f"  total synced trades : {total_trades}")
        if mean_spread is not None:
            print(f"  mean spread (bps)   : {mean_spread:.4f}")
        if mean_obi1 is not None:
            print(f"  mean OBI L1         : {mean_obi1:.4f}")
        if std_ofi1 is not None:
            print(f"  std OFI L1 / bucket : {std_ofi1:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
