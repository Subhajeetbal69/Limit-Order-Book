"""CLI script to generate the Market Microstructure Atlas markdown report and figures."""

import argparse
import sys

from lob_research.config import load_settings
from lob_research.research.atlas import generate_atlas_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Market Microstructure Atlas report from recorded tapes & features."
    )
    parser.add_argument("--config", default="config/settings.toml")
    parser.add_argument("--grid-ms", type=int, default=100)
    parser.add_argument(
        "--output",
        default="report/market_microstructure_atlas.md",
        help="Output markdown report path",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(args.config)
    out = generate_atlas_report(
        settings.market.symbols,
        raw_dir=settings.storage.raw_dir,
        processed_dir=settings.storage.processed_dir,
        report_path=args.output,
        grid_ms=args.grid_ms,
    )
    print(f"Generated Market Microstructure Atlas: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
