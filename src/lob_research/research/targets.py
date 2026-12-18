"""Forward return targets, horizon formatting, and embargoed chronological splits."""

import polars as pl

DEFAULT_HORIZONS_MS: tuple[int, ...] = (100, 500, 1000, 5000, 10_000, 30_000, 60_000)


def horizon_label(horizon_ms: int) -> str:
    """Format millisecond horizon into a readable column suffix (e.g. '100ms', '5s')."""
    if horizon_ms < 1000 or horizon_ms % 1000 != 0:
        return f"{horizon_ms}ms"
    return f"{horizon_ms // 1000}s"


def add_forward_targets(
    df: pl.DataFrame,
    *,
    horizons_ms: tuple[int, ...] = DEFAULT_HORIZONS_MS,
    grid_ms: int = 100,
) -> pl.DataFrame:
    """Add leak-free forward mid-price returns (bps) and directions within each segment_id.

    A forward target at horizon `h` is only populated when the shifted row belongs to the
    same contiguous `segment_id` and its timestamp is exact (`ts_ms + h == next_ts_ms`).
    """
    if df.is_empty():
        return df

    out = df.sort(["segment_id", "ts_ms"])
    exprs: list[pl.Expr] = []

    for h_ms in horizons_ms:
        if h_ms % grid_ms != 0:
            raise ValueError(f"Horizon {h_ms}ms must be a multiple of grid_ms={grid_ms}ms")
        steps = h_ms // grid_ms
        lbl = horizon_label(h_ms)

        fwd_mid = pl.col("mid_price").shift(-steps).over("segment_id")
        fwd_ts = pl.col("ts_ms").shift(-steps).over("segment_id")
        valid = fwd_ts.is_not_null() & ((fwd_ts - pl.col("ts_ms")) == h_ms)

        ret_expr = (
            pl.when(valid & (pl.col("mid_price") > 0))
            .then(((fwd_mid - pl.col("mid_price")) / pl.col("mid_price")) * 10_000.0)
            .otherwise(None)
            .alias(f"fwd_ret_{lbl}_bps")
        )
        mid_expr = pl.when(valid).then(fwd_mid).otherwise(None).alias(f"fwd_mid_{lbl}")
        dir_expr = (
            pl.when(valid & (fwd_mid > pl.col("mid_price")))
            .then(1)
            .when(valid & (fwd_mid < pl.col("mid_price")))
            .then(-1)
            .when(valid)
            .then(0)
            .otherwise(None)
            .alias(f"fwd_dir_{lbl}")
        )
        exprs.extend([mid_expr, ret_expr, dir_expr])

    return out.with_columns(exprs)


def purged_time_split(
    df: pl.DataFrame,
    *,
    train_frac: float = 0.7,
    embargo_ms: int = 60_000,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Chronologically split DataFrame into train and test with an embargo buffer.

    Drops any training rows whose forward label window `[ts_ms, ts_ms + embargo_ms]`
    could overlap with the start of the test split.
    """
    if not 0.1 <= train_frac <= 0.95:
        raise ValueError(f"train_frac must be in [0.1, 0.95], got {train_frac}")
    if df.is_empty():
        return df, df

    ordered = df.sort("ts_ms")
    split_idx = int(ordered.height * train_frac)
    split_idx = max(1, min(split_idx, ordered.height - 1))
    split_ts = int(ordered[split_idx, "ts_ms"])

    train_df = ordered.filter(pl.col("ts_ms") < (split_ts - embargo_ms))
    test_df = ordered.filter(pl.col("ts_ms") >= split_ts)

    # On very short tapes where embargo_ms >= train duration, fall back gracefully to 1-step gap
    if train_df.is_empty() and ordered.height >= 4:
        train_df = ordered.slice(0, max(1, split_idx - 1))

    return train_df, test_df
