"""Causal replay-to-grid aggregation and rolling microstructure feature pipeline."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from lob_research.book.order_book import L2State
from lob_research.book.replay import (
    ReplayedBookUpdate,
    ReplayedBoundary,
    ReplayedTrade,
    ReplayItem,
    TapeReplayer,
)
from lob_research.features.indicators import (
    BookSnapshotMetrics,
    compute_effective_spread_bps,
    compute_ofi,
    compute_snapshot_metrics,
)
from lob_research.ingestion.storage import TapeReader


@dataclass(slots=True)
class _BucketAccum:
    """Mutable flow accumulators for one fixed clock-time grid bucket."""

    bid_ofi_l1: float = 0.0
    ask_ofi_l1: float = 0.0
    ofi_l1: float = 0.0
    bid_ofi_l5: float = 0.0
    ask_ofi_l5: float = 0.0
    ofi_l5: float = 0.0
    book_update_count: int = 0
    trade_count: int = 0
    buy_volume: float = 0.0
    sell_volume: float = 0.0
    signed_volume: float = 0.0
    quote_volume: float = 0.0
    eff_spread_bps_sum: float = 0.0

    def reset(self) -> None:
        self.bid_ofi_l1 = 0.0
        self.ask_ofi_l1 = 0.0
        self.ofi_l1 = 0.0
        self.bid_ofi_l5 = 0.0
        self.ask_ofi_l5 = 0.0
        self.ofi_l5 = 0.0
        self.book_update_count = 0
        self.trade_count = 0
        self.buy_volume = 0.0
        self.sell_volume = 0.0
        self.signed_volume = 0.0
        self.quote_volume = 0.0
        self.eff_spread_bps_sum = 0.0


def _build_grid_row(
    symbol: str,
    ts_ms: int,
    segment_id: int,
    metrics: BookSnapshotMetrics,
    accum: _BucketAccum,
) -> dict[str, Any]:
    mean_eff_spread_bps = (
        accum.eff_spread_bps_sum / accum.trade_count if accum.trade_count > 0 else None
    )
    return {
        "symbol": symbol,
        "ts_ms": ts_ms,
        "segment_id": segment_id,
        "best_bid": metrics.best_bid,
        "best_ask": metrics.best_ask,
        "bid_qty_l1": metrics.bid_qty_l1,
        "ask_qty_l1": metrics.ask_qty_l1,
        "mid_price": metrics.mid_price,
        "spread": metrics.spread,
        "spread_bps": metrics.spread_bps,
        "microprice": metrics.microprice,
        "microprice_diff_bps": metrics.microprice_diff_bps,
        "obi_l1": metrics.obi_l1,
        "obi_l3": metrics.obi_l3,
        "obi_l5": metrics.obi_l5,
        "obi_l10": metrics.obi_l10,
        "obi_weighted": metrics.obi_weighted,
        "bid_depth_l5": metrics.bid_depth_l5,
        "ask_depth_l5": metrics.ask_depth_l5,
        "bid_depth_l10": metrics.bid_depth_l10,
        "ask_depth_l10": metrics.ask_depth_l10,
        "bid_ofi_l1": accum.bid_ofi_l1,
        "ask_ofi_l1": accum.ask_ofi_l1,
        "ofi_l1": accum.ofi_l1,
        "bid_ofi_l5": accum.bid_ofi_l5,
        "ask_ofi_l5": accum.ask_ofi_l5,
        "ofi_l5": accum.ofi_l5,
        "book_update_count": accum.book_update_count,
        "trade_count": accum.trade_count,
        "buy_volume": accum.buy_volume,
        "sell_volume": accum.sell_volume,
        "signed_volume": accum.signed_volume,
        "quote_volume": accum.quote_volume,
        "eff_spread_bps_sum": accum.eff_spread_bps_sum,
        "mean_eff_spread_bps": mean_eff_spread_bps,
    }


def _empty_grid_schema() -> dict[str, pl.DataType]:
    return {
        "symbol": pl.String,
        "ts_ms": pl.Int64,
        "segment_id": pl.Int64,
        "best_bid": pl.Float64,
        "best_ask": pl.Float64,
        "bid_qty_l1": pl.Float64,
        "ask_qty_l1": pl.Float64,
        "mid_price": pl.Float64,
        "spread": pl.Float64,
        "spread_bps": pl.Float64,
        "microprice": pl.Float64,
        "microprice_diff_bps": pl.Float64,
        "obi_l1": pl.Float64,
        "obi_l3": pl.Float64,
        "obi_l5": pl.Float64,
        "obi_l10": pl.Float64,
        "obi_weighted": pl.Float64,
        "bid_depth_l5": pl.Float64,
        "ask_depth_l5": pl.Float64,
        "bid_depth_l10": pl.Float64,
        "ask_depth_l10": pl.Float64,
        "bid_ofi_l1": pl.Float64,
        "ask_ofi_l1": pl.Float64,
        "ofi_l1": pl.Float64,
        "bid_ofi_l5": pl.Float64,
        "ask_ofi_l5": pl.Float64,
        "ofi_l5": pl.Float64,
        "book_update_count": pl.Int64,
        "trade_count": pl.Int64,
        "buy_volume": pl.Float64,
        "sell_volume": pl.Float64,
        "signed_volume": pl.Float64,
        "quote_volume": pl.Float64,
        "eff_spread_bps_sum": pl.Float64,
        "mean_eff_spread_bps": pl.Float64,
    }


def replay_to_grid_dataframe(
    symbol: str,
    items: Iterator[ReplayItem],
    *,
    grid_ms: int = 100,
    max_ffill_gap_ms: int = 10_000,
) -> pl.DataFrame:
    """Aggregate a Replayer stream onto a strictly causal clock-time grid.

    Each row at `ts_ms` reflects the latest synchronized L2 book state observed at or
    before `ts_ms` plus cumulative order-flow / trade metrics over `(ts_ms - grid_ms, ts_ms]`.
    Continuity breaks (ReplayedBoundary or stalls > max_ffill_gap_ms) increment `segment_id`
    and reset OFI differentials so no feature ever spans a gap.
    """
    if grid_ms <= 0:
        raise ValueError(f"grid_ms must be positive, got {grid_ms}")

    sym = symbol.upper()
    rows: list[dict[str, Any]] = []
    segment_id = 0
    prev_state: L2State | None = None
    last_metrics: BookSnapshotMetrics | None = None
    last_metrics_for_ffill: BookSnapshotMetrics | None = None
    current_bucket_ms: int | None = None
    accum = _BucketAccum()

    def advance_to(next_bucket_ms: int) -> None:
        nonlocal current_bucket_ms, segment_id, prev_state, last_metrics, last_metrics_for_ffill
        if current_bucket_ms is None:
            current_bucket_ms = next_bucket_ms
            return
        if next_bucket_ms <= current_bucket_ms:
            return

        if last_metrics is not None:
            rows.append(_build_grid_row(sym, current_bucket_ms, segment_id, last_metrics, accum))
            accum.reset()

            gap_ms = next_bucket_ms - current_bucket_ms
            if gap_ms > max_ffill_gap_ms:
                segment_id += 1
                prev_state = None
                last_metrics = None
                last_metrics_for_ffill = None
                current_bucket_ms = next_bucket_ms
                return

            fill_ts = current_bucket_ms + grid_ms
            ffill_metrics = last_metrics_for_ffill or last_metrics
            while fill_ts < next_bucket_ms:
                rows.append(_build_grid_row(sym, fill_ts, segment_id, ffill_metrics, accum))
                fill_ts += grid_ms

        accum.reset()
        current_bucket_ms = next_bucket_ms

    for item in items:
        if isinstance(item, ReplayedBoundary):
            if current_bucket_ms is not None and last_metrics is not None:
                rows.append(
                    _build_grid_row(sym, current_bucket_ms, segment_id, last_metrics, accum)
                )
            accum.reset()
            segment_id += 1
            prev_state = None
            last_metrics = None
            last_metrics_for_ffill = None
            current_bucket_ms = None
            continue

        event_ms = item.received_at_ns // 1_000_000
        bucket_end_ms = ((event_ms // grid_ms) + 1) * grid_ms
        advance_to(bucket_end_ms)

        if isinstance(item, ReplayedBookUpdate):
            metrics = compute_snapshot_metrics(item.state)
            if prev_state is not None:
                ofi = compute_ofi(prev_state, item.state, max_levels=5)
                accum.bid_ofi_l1 += ofi.bid_ofi_l1
                accum.ask_ofi_l1 += ofi.ask_ofi_l1
                accum.ofi_l1 += ofi.ofi_l1
                accum.bid_ofi_l5 += ofi.bid_ofi_l5
                accum.ask_ofi_l5 += ofi.ask_ofi_l5
                accum.ofi_l5 += ofi.ofi_l5
                accum.book_update_count += 1
            prev_state = item.state
            last_metrics = metrics
            last_metrics_for_ffill = metrics

        elif isinstance(item, ReplayedTrade):
            if not item.is_book_synced or item.book_state is None:
                continue
            qty = float(item.trade.qty)
            price = float(item.trade.price)
            accum.trade_count += 1
            if item.trade.is_buyer_maker:
                accum.sell_volume += qty
                accum.signed_volume -= qty
            else:
                accum.buy_volume += qty
                accum.signed_volume += qty
            accum.quote_volume += price * qty
            accum.eff_spread_bps_sum += compute_effective_spread_bps(item.trade, item.book_state)

    if current_bucket_ms is not None and last_metrics is not None:
        rows.append(_build_grid_row(sym, current_bucket_ms, segment_id, last_metrics, accum))

    if not rows:
        return pl.DataFrame(schema=_empty_grid_schema())

    return pl.DataFrame(rows, schema=_empty_grid_schema())


def add_rolling_features(df: pl.DataFrame, *, grid_ms: int = 100) -> pl.DataFrame:
    """Add strictly causal rolling OFI, trade flow, liquidity depletion, and volatility features."""
    if df.is_empty():
        return df

    steps_1s = max(1, round(1000 / grid_ms))
    steps_5s = max(1, round(5000 / grid_ms))
    steps_10s = max(1, round(10_000 / grid_ms))
    steps_30s = max(1, round(30_000 / grid_ms))

    # Step 1: base per-step returns & depth totals
    out = df.sort(["segment_id", "ts_ms"]).with_columns(
        [
            (
                (pl.col("mid_price") - pl.col("mid_price").shift(1).over("segment_id"))
                / pl.col("mid_price").shift(1).over("segment_id")
                * 10_000.0
            ).alias("ret_1step_bps"),
            (0.5 * (pl.col("bid_qty_l1") + pl.col("ask_qty_l1"))).alias("avg_depth_l1"),
            (0.5 * (pl.col("bid_depth_l5") + pl.col("ask_depth_l5"))).alias("avg_depth_l5"),
        ]
    )

    # Step 2: causal rolling sums, means, and realized volatility within each contiguous segment
    out = out.with_columns(
        [
            pl.col("ofi_l1").rolling_sum(steps_1s, min_samples=1).over("segment_id").alias("ofi_l1_1s"),
            pl.col("ofi_l1").rolling_sum(steps_5s, min_samples=1).over("segment_id").alias("ofi_l1_5s"),
            pl.col("ofi_l1")
            .rolling_sum(steps_10s, min_samples=1)
            .over("segment_id")
            .alias("ofi_l1_10s"),
            pl.col("bid_ofi_l1")
            .rolling_sum(steps_1s, min_samples=1)
            .over("segment_id")
            .alias("bid_ofi_l1_1s"),
            pl.col("ask_ofi_l1")
            .rolling_sum(steps_1s, min_samples=1)
            .over("segment_id")
            .alias("ask_ofi_l1_1s"),
            pl.col("ofi_l5").rolling_sum(steps_1s, min_samples=1).over("segment_id").alias("ofi_l5_1s"),
            pl.col("ofi_l5").rolling_sum(steps_5s, min_samples=1).over("segment_id").alias("ofi_l5_5s"),
            pl.col("ofi_l5")
            .rolling_sum(steps_10s, min_samples=1)
            .over("segment_id")
            .alias("ofi_l5_10s"),
            pl.col("bid_ofi_l5")
            .rolling_sum(steps_1s, min_samples=1)
            .over("segment_id")
            .alias("bid_ofi_l5_1s"),
            pl.col("ask_ofi_l5")
            .rolling_sum(steps_1s, min_samples=1)
            .over("segment_id")
            .alias("ask_ofi_l5_1s"),
            pl.col("avg_depth_l1")
            .rolling_mean(steps_5s, min_samples=1)
            .over("segment_id")
            .alias("avg_depth_l1_5s"),
            pl.col("avg_depth_l5")
            .rolling_mean(steps_5s, min_samples=1)
            .over("segment_id")
            .alias("avg_depth_l5_5s"),
            pl.col("signed_volume")
            .rolling_sum(steps_1s, min_samples=1)
            .over("segment_id")
            .alias("signed_vol_1s"),
            pl.col("signed_volume")
            .rolling_sum(steps_5s, min_samples=1)
            .over("segment_id")
            .alias("signed_vol_5s"),
            pl.col("buy_volume")
            .rolling_sum(steps_1s, min_samples=1)
            .over("segment_id")
            .alias("buy_vol_1s"),
            pl.col("sell_volume")
            .rolling_sum(steps_1s, min_samples=1)
            .over("segment_id")
            .alias("sell_vol_1s"),
            pl.col("trade_count")
            .rolling_sum(steps_1s, min_samples=1)
            .over("segment_id")
            .alias("trade_count_1s"),
            pl.col("trade_count")
            .rolling_sum(steps_5s, min_samples=1)
            .over("segment_id")
            .alias("trade_count_5s"),
            pl.col("eff_spread_bps_sum")
            .rolling_sum(steps_5s, min_samples=1)
            .over("segment_id")
            .alias("_eff_spread_sum_5s"),
            pl.col("ret_1step_bps")
            .rolling_std(steps_5s, min_samples=2)
            .over("segment_id")
            .alias("realized_vol_5s_bps"),
            pl.col("ret_1step_bps")
            .rolling_std(steps_30s, min_samples=2)
            .over("segment_id")
            .alias("realized_vol_30s_bps"),
            pl.col("ask_depth_l5").shift(steps_1s).over("segment_id").alias("_ask_depth_l5_lag1s"),
            pl.col("bid_depth_l5").shift(steps_1s).over("segment_id").alias("_bid_depth_l5_lag1s"),
            pl.col("ask_qty_l1").shift(steps_1s).over("segment_id").alias("_ask_qty_l1_lag1s"),
        ]
    )

    # Step 3: depth-normalized OFI, trade imbalance, liquidity depletion ratios
    out = out.with_columns(
        [
            pl.when(pl.col("avg_depth_l1_5s") > 0)
            .then(pl.col("ofi_l1_1s") / pl.col("avg_depth_l1_5s"))
            .otherwise(0.0)
            .alias("ofi_l1_1s_norm"),
            pl.when(pl.col("avg_depth_l5_5s") > 0)
            .then(pl.col("ofi_l5_1s") / pl.col("avg_depth_l5_5s"))
            .otherwise(0.0)
            .alias("ofi_l5_1s_norm"),
            pl.when((pl.col("buy_vol_1s") + pl.col("sell_vol_1s")) > 0)
            .then(
                (pl.col("buy_vol_1s") - pl.col("sell_vol_1s"))
                / (pl.col("buy_vol_1s") + pl.col("sell_vol_1s"))
            )
            .otherwise(0.0)
            .alias("trade_imbalance_1s"),
            pl.when(pl.col("trade_count_5s") > 0)
            .then(pl.col("_eff_spread_sum_5s") / pl.col("trade_count_5s"))
            .otherwise(None)
            .alias("mean_eff_spread_bps_5s"),
            pl.when(pl.col("_ask_depth_l5_lag1s") > 0)
            .then((pl.col("ask_depth_l5") - pl.col("_ask_depth_l5_lag1s")) / pl.col("_ask_depth_l5_lag1s"))
            .otherwise(None)
            .alias("ask_depth_l5_chg_1s"),
            pl.when(pl.col("_bid_depth_l5_lag1s") > 0)
            .then((pl.col("bid_depth_l5") - pl.col("_bid_depth_l5_lag1s")) / pl.col("_bid_depth_l5_lag1s"))
            .otherwise(None)
            .alias("bid_depth_l5_chg_1s"),
            pl.when(pl.col("_ask_qty_l1_lag1s") > 0)
            .then((pl.col("ask_qty_l1") - pl.col("_ask_qty_l1_lag1s")) / pl.col("_ask_qty_l1_lag1s"))
            .otherwise(None)
            .alias("ask_qty_l1_chg_1s"),
        ]
    ).drop(["_eff_spread_sum_5s", "_ask_depth_l5_lag1s", "_bid_depth_l5_lag1s", "_ask_qty_l1_lag1s"])

    return out


def build_feature_dataset(
    raw_dir: Path | str,
    processed_dir: Path | str,
    symbol: str,
    *,
    grid_ms: int = 100,
    snapshot_depth: int = 10,
) -> tuple[pl.DataFrame, Path]:
    """Replay raw tape for `symbol`, compute indicators & rolling features, and save Parquet."""
    sym = symbol.upper()
    reader = TapeReader.for_symbol(raw_dir, sym)
    if not reader.paths:
        raise FileNotFoundError(f"No raw tape files found for {sym} in {raw_dir}")

    replayer = TapeReplayer(sym, snapshot_depth=snapshot_depth)
    grid_df = replay_to_grid_dataframe(
        sym,
        replayer.replay(reader.iter_records()),
        grid_ms=grid_ms,
    )
    features_df = add_rolling_features(grid_df, grid_ms=grid_ms)

    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym}_features_{grid_ms}ms.parquet"
    features_df.write_parquet(out_path)
    return features_df, out_path
