"""Empirical microstructure studies answering Q1-Q7 and core OFI hypotheses."""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy import stats

from lob_research.book.replay import ReplayedBoundary, ReplayedTrade, TapeReplayer
from lob_research.ingestion.storage import TapeReader
from lob_research.research.statistics import (
    DieboldMarianoResult,
    HACRegressionResult,
    diebold_mariano_test,
    hac_univariate_ols,
    oos_r2,
)
from lob_research.research.targets import horizon_label, purged_time_split


@dataclass(frozen=True, slots=True)
class HorizonDecayPoint:
    """Predictive power of an indicator at one forward horizon."""

    horizon_ms: int
    horizon: str
    feature: str
    hac: HACRegressionResult
    r2_oos: float
    ic_oos: float
    n_oos: int


@dataclass(frozen=True, slots=True)
class HypothesisQuadrantResult:
    """Empirical test of buy-side OFI increase + ask-side liquidity decrease -> up move."""

    horizon_ms: int
    horizon: str
    n_total: int
    n_hypothesis: int
    p_up_baseline: float
    p_up_hypothesis: float
    p_up_other: float
    lift_pct_pts: float
    z_stat: float
    p_value: float
    interaction_coef: float | None
    interaction_p_value: float | None


@dataclass(frozen=True, slots=True)
class MicropriceHorizonResult:
    """Comparison of Microprice vs Mid-price forecasting future Mid-price."""

    horizon_ms: int
    horizon: str
    dm: DieboldMarianoResult
    diff_regression: HACRegressionResult


@dataclass(frozen=True, slots=True)
class RegimeEffectPoint:
    """Predictive regression conditioned on a market regime (e.g. volatility or depth)."""

    regime: str
    feature: str
    hac: HACRegressionResult


@dataclass(frozen=True, slots=True)
class JumpTrajectoryPoint:
    """Average microstructure state at relative offset `k * grid_ms` around large jumps."""

    offset_ms: int
    n_events: int
    rel_depth_l5: float
    spread_bps: float
    signed_ofi_l5: float


@dataclass(frozen=True, slots=True)
class MakerMarkoutRegime:
    """Passive liquidity-provider markout PnL (bps) by market condition."""

    regime: str
    horizon_ms: int
    horizon: str
    n_trades: int
    mean_markout_bps: float
    std_err_bps: float


def _available_horizons(
    df: pl.DataFrame,
    horizons_ms: tuple[int, ...],
) -> tuple[int, ...]:
    avail: list[int] = []
    for h_ms in horizons_ms:
        col = f"fwd_ret_{horizon_label(h_ms)}_bps"
        if col in df.columns and df.filter(pl.col(col).is_not_null()).height >= 15:
            avail.append(h_ms)
    return tuple(avail)


def study_ofi_signal_decay(
    df: pl.DataFrame,
    *,
    horizons_ms: tuple[int, ...],
    grid_ms: int = 100,
    feature_col: str = "ofi_l1_1s_norm",
    train_frac: float = 0.7,
) -> list[HorizonDecayPoint]:
    """Q1 & Q3: Measure OFI predictive power and decay across forward horizons."""
    results: list[HorizonDecayPoint] = []
    avail = _available_horizons(df, horizons_ms)
    if not avail:
        return results

    embargo_ms = max(avail)
    train_df, test_df = purged_time_split(df, train_frac=train_frac, embargo_ms=embargo_ms)

    for h_ms in avail:
        lbl = horizon_label(h_ms)
        target_col = f"fwd_ret_{lbl}_bps"
        maxlags = max(1, h_ms // grid_ms)

        full_valid = df.select([feature_col, target_col]).drop_nulls()
        hac = hac_univariate_ols(
            full_valid[feature_col].to_numpy(),
            full_valid[target_col].to_numpy(),
            maxlags=maxlags,
        )

        tr_valid = train_df.select([feature_col, target_col]).drop_nulls()
        te_valid = test_df.select([feature_col, target_col]).drop_nulls()
        if tr_valid.height >= 10 and te_valid.height >= 10:
            x_tr = tr_valid[feature_col].to_numpy()
            y_tr = tr_valid[target_col].to_numpy()
            x_te = te_valid[feature_col].to_numpy()
            y_te = te_valid[target_col].to_numpy()
            fit = hac_univariate_ols(x_tr, y_tr, maxlags=maxlags)
            y_pred = fit.intercept + fit.slope * x_te
            r2_out = oos_r2(y_te, y_pred)
            ic_out = (
                float(np.corrcoef(x_te, y_te)[0, 1])
                if np.std(x_te) > 0 and np.std(y_te) > 0
                else 0.0
            )
            n_oos = int(y_te.size)
        else:
            r2_out = float("nan")
            ic_out = float("nan")
            n_oos = 0

        results.append(
            HorizonDecayPoint(
                horizon_ms=h_ms,
                horizon=lbl,
                feature=feature_col,
                hac=hac,
                r2_oos=r2_out,
                ic_oos=ic_out,
                n_oos=n_oos,
            )
        )
    return results


def study_buy_flow_ask_depletion(
    df: pl.DataFrame,
    *,
    horizons_ms: tuple[int, ...],
) -> list[HypothesisQuadrantResult]:
    """Core hypothesis: buy OFI increasing + ask liquidity decreasing -> higher P(up)."""
    results: list[HypothesisQuadrantResult] = []
    for h_ms in _available_horizons(df, horizons_ms):
        lbl = horizon_label(h_ms)
        dir_col = f"fwd_dir_{lbl}"
        sub = df.select(["bid_ofi_l5_1s", "ask_ofi_l5_1s", dir_col]).drop_nulls()
        if sub.height < 20:
            continue

        bid_flow = sub["bid_ofi_l5_1s"].to_numpy()
        ask_flow = sub["ask_ofi_l5_1s"].to_numpy()
        y_up = (sub[dir_col].to_numpy() > 0).astype(float)

        cond_hyp = (bid_flow > 0) & (ask_flow < 0)
        n_total = int(y_up.size)
        n_hyp = int(np.sum(cond_hyp))
        n_other = n_total - n_hyp
        if n_hyp < 5 or n_other < 5:
            continue

        p_base = float(np.mean(y_up))
        p_hyp = float(np.mean(y_up[cond_hyp]))
        p_other = float(np.mean(y_up[~cond_hyp]))
        lift = (p_hyp - p_other) * 100.0

        # Two-proportion z-test
        se = math.sqrt(max(1e-12, p_base * (1.0 - p_base) * (1.0 / n_hyp + 1.0 / n_other)))
        z_stat = (p_hyp - p_other) / se
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))

        # Logistic regression with buy_flow_z * ask_depletion_z interaction
        inter_coef: float | None = None
        inter_p: float | None = None
        b_std = float(np.std(bid_flow))
        a_std = float(np.std(ask_flow))
        if b_std > 0 and a_std > 0 and 0.01 < p_base < 0.99:
            b_z = (bid_flow - np.mean(bid_flow)) / b_std
            ask_depl_z = -(ask_flow - np.mean(ask_flow)) / a_std
            design = np.column_stack([np.ones(n_total), b_z, ask_depl_z, b_z * ask_depl_z])
            try:
                logit = sm.Logit(y_up, design).fit(disp=False, maxiter=100)
                inter_coef = float(logit.params[3])
                inter_p = float(logit.pvalues[3])
            except (np.linalg.LinAlgError, ValueError):
                pass

        results.append(
            HypothesisQuadrantResult(
                horizon_ms=h_ms,
                horizon=lbl,
                n_total=n_total,
                n_hypothesis=n_hyp,
                p_up_baseline=p_base,
                p_up_hypothesis=p_hyp,
                p_up_other=p_other,
                lift_pct_pts=lift,
                z_stat=z_stat,
                p_value=p_val,
                interaction_coef=inter_coef,
                interaction_p_value=inter_p,
            )
        )
    return results


def study_microprice_vs_midprice(
    df: pl.DataFrame,
    *,
    horizons_ms: tuple[int, ...],
    grid_ms: int = 100,
) -> list[MicropriceHorizonResult]:
    """Q2: Compare Microprice vs Mid-price as forecasts of future Mid-price."""
    results: list[MicropriceHorizonResult] = []
    for h_ms in _available_horizons(df, horizons_ms):
        lbl = horizon_label(h_ms)
        fwd_col = f"fwd_mid_{lbl}"
        ret_col = f"fwd_ret_{lbl}_bps"
        sub = df.select(["mid_price", "microprice", "microprice_diff_bps", fwd_col, ret_col]).drop_nulls()
        if sub.height < 15:
            continue

        maxlags = max(1, h_ms // grid_ms)
        dm = diebold_mariano_test(
            actual=sub[fwd_col].to_numpy(),
            forecast_a=sub["mid_price"].to_numpy(),
            forecast_b=sub["microprice"].to_numpy(),
            maxlags=maxlags,
        )
        reg = hac_univariate_ols(
            sub["microprice_diff_bps"].to_numpy(),
            sub[ret_col].to_numpy(),
            maxlags=maxlags,
        )
        results.append(
            MicropriceHorizonResult(
                horizon_ms=h_ms,
                horizon=lbl,
                dm=dm,
                diff_regression=reg,
            )
        )
    return results


def study_obi_by_volatility_regime(
    df: pl.DataFrame,
    *,
    horizon_ms: int = 1000,
    grid_ms: int = 100,
) -> list[RegimeEffectPoint]:
    """Q4: Compare static OBI vs flow OFI across Low/Medium/High volatility regimes."""
    lbl = horizon_label(horizon_ms)
    target_col = f"fwd_ret_{lbl}_bps"
    vol_col = "realized_vol_30s_bps"
    if vol_col not in df.columns or df.filter(pl.col(vol_col).is_not_null()).height < 60:
        vol_col = "realized_vol_5s_bps"

    sub = df.select([vol_col, "obi_l1", "ofi_l1_1s_norm", target_col]).drop_nulls()
    if sub.height < 30:
        return []

    vol_arr = sub[vol_col].to_numpy()
    q33, q67 = np.quantile(vol_arr, [1 / 3, 2 / 3])
    if q33 == q67:
        return []

    maxlags = max(1, horizon_ms // grid_ms)
    masks = {
        "Low Vol": vol_arr <= q33,
        "Med Vol": (vol_arr > q33) & (vol_arr <= q67),
        "High Vol": vol_arr > q67,
    }
    out: list[RegimeEffectPoint] = []
    for regime_name, mask in masks.items():
        if int(np.sum(mask)) < 10:
            continue
        y = sub[target_col].to_numpy()[mask]
        for feat in ("obi_l1", "ofi_l1_1s_norm"):
            x = sub[feat].to_numpy()[mask]
            out.append(
                RegimeEffectPoint(
                    regime=regime_name,
                    feature=feat,
                    hac=hac_univariate_ols(x, y, maxlags=maxlags),
                )
            )
    return out


def study_liquidity_depletion_before_jumps(
    df: pl.DataFrame,
    *,
    jump_sigma: float = 3.0,
    window_steps: int = 30,
    grid_ms: int = 100,
) -> list[JumpTrajectoryPoint]:
    """Q5: Event study of depth, spread, and directional OFI around large mid-price jumps."""
    sub = df.select(
        ["segment_id", "ts_ms", "ret_1step_bps", "avg_depth_l5", "spread_bps", "ofi_l5"]
    ).drop_nulls()
    if sub.height < (2 * window_steps + 10):
        return []

    ret = sub["ret_1step_bps"].to_numpy()
    nonzero_ret = ret[ret != 0.0]
    if nonzero_ret.size < 10:
        return []
    sigma = float(np.std(nonzero_ret))
    if sigma <= 0.0:
        return []

    threshold = jump_sigma * sigma
    seg = sub["segment_id"].to_numpy()
    depth = sub["avg_depth_l5"].to_numpy()
    spread = sub["spread_bps"].to_numpy()
    ofi = sub["ofi_l5"].to_numpy()

    event_indices: list[int] = []
    last_idx = -window_steps - 1
    for i in range(window_steps, len(ret) - window_steps):
        if i - last_idx <= window_steps:
            continue
        if abs(ret[i]) >= threshold and seg[i - window_steps] == seg[i + window_steps]:
            event_indices.append(i)
            last_idx = i

    if not event_indices:
        return []

    trajectories: list[JumpTrajectoryPoint] = []
    baselines = [float(np.mean(depth[i - window_steps : i - window_steps // 2])) for i in event_indices]

    for k in range(-window_steps, window_steps + 1):
        rel_depths: list[float] = []
        spreads: list[float] = []
        signed_ofis: list[float] = []
        for idx, base_d in zip(event_indices, baselines, strict=True):
            pos = idx + k
            if base_d > 0:
                rel_depths.append(float(depth[pos] / base_d))
            spreads.append(float(spread[pos]))
            jump_sign = 1.0 if ret[idx] > 0 else -1.0
            signed_ofis.append(jump_sign * float(ofi[pos]))

        trajectories.append(
            JumpTrajectoryPoint(
                offset_ms=k * grid_ms,
                n_events=len(event_indices),
                rel_depth_l5=float(np.mean(rel_depths)) if rel_depths else 1.0,
                spread_bps=float(np.mean(spreads)),
                signed_ofi_l5=float(np.mean(signed_ofis)),
            )
        )
    return trajectories


def study_market_order_informativeness(
    df: pl.DataFrame,
    *,
    horizon_ms: int = 5000,
    grid_ms: int = 100,
) -> list[RegimeEffectPoint]:
    """Q6: Test whether aggressive market order imbalance has higher impact in thin/wide regimes."""
    lbl = horizon_label(horizon_ms)
    target_col = f"fwd_ret_{lbl}_bps"
    sub = df.filter(pl.col("trade_count_1s") > 0).select(
        ["avg_depth_l5", "spread_bps", "trade_imbalance_1s", target_col]
    ).drop_nulls()
    if sub.height < 30:
        return []

    depth_med = float(sub["avg_depth_l5"].median())
    spread_med = float(sub["spread_bps"].median())
    maxlags = max(1, horizon_ms // grid_ms)

    regimes = {
        "Thin Book (<= med depth)": sub["avg_depth_l5"].to_numpy() <= depth_med,
        "Thick Book (> med depth)": sub["avg_depth_l5"].to_numpy() > depth_med,
        "Wide Spread (>= med spread)": sub["spread_bps"].to_numpy() >= spread_med,
        "Tight Spread (< med spread)": sub["spread_bps"].to_numpy() < spread_med,
    }
    out: list[RegimeEffectPoint] = []
    y_all = sub[target_col].to_numpy()
    x_all = sub["trade_imbalance_1s"].to_numpy()

    for name, mask in regimes.items():
        if int(np.sum(mask)) < 10:
            continue
        out.append(
            RegimeEffectPoint(
                regime=name,
                feature="trade_imbalance_1s",
                hac=hac_univariate_ols(x_all[mask], y_all[mask], maxlags=maxlags),
            )
        )
    return out


def study_adverse_selection_markouts(
    raw_dir: Path | str,
    symbol: str,
    feature_df: pl.DataFrame,
    *,
    horizons_ms: tuple[int, ...] = (500, 1000, 5000, 10_000),
    grid_ms: int = 100,
) -> list[MakerMarkoutRegime]:
    """Q7: Measure passive liquidity-provider markout PnL across benign vs toxic regimes.

    For each aggressive market trade (direction d_t in {+1, -1}), the passive maker
    took -d_t at P_trade. Maker markout at horizon h is:
        -d_t * (Mid_{t+h} - P_trade) / Mid_t * 10^4  (bps)
    Negative markouts indicate adverse selection (toxic flow pushing through the fill).
    """
    sym = symbol.upper()
    reader = TapeReader.for_symbol(raw_dir, sym)
    if not reader.paths or feature_df.is_empty():
        return []

    replayer = TapeReplayer(sym, snapshot_depth=5)
    segment_id = 0
    trade_rows: list[dict[str, float | int]] = []
    for item in replayer.replay(reader.iter_records()):
        if isinstance(item, ReplayedBoundary):
            segment_id += 1
            continue
        if isinstance(item, ReplayedTrade) and item.is_book_synced and item.book_state is not None:
            ts_ms = item.received_at_ns // 1_000_000
            bucket_ms = ((ts_ms // grid_ms) + 1) * grid_ms
            direction = -1.0 if item.trade.is_buyer_maker else 1.0
            trade_rows.append(
                {
                    "segment_id": segment_id,
                    "ts_ms": bucket_ms,
                    "trade_price": float(item.trade.price),
                    "direction": direction,
                }
            )

    if len(trade_rows) < 10:
        return []

    trades_pl = pl.DataFrame(trade_rows)
    avail = _available_horizons(feature_df, horizons_ms)
    if not avail:
        return []

    join_cols = [
        "segment_id",
        "ts_ms",
        "mid_price",
        "ofi_l5_1s",
        "realized_vol_5s_bps",
        *[f"fwd_mid_{horizon_label(h)}" for h in avail],
    ]
    joined = trades_pl.join(
        feature_df.select([c for c in join_cols if c in feature_df.columns]),
        on=["segment_id", "ts_ms"],
        how="inner",
    )
    if joined.height < 10:
        return []

    vol_vals = joined["realized_vol_5s_bps"].drop_nulls().to_numpy()
    vol_high_thresh = float(np.quantile(vol_vals, 0.75)) if vol_vals.size >= 8 else float("inf")
    aligned_ofi = joined["direction"].to_numpy() * joined["ofi_l5_1s"].to_numpy()
    ofi_toxic_thresh = (
        float(np.quantile(aligned_ofi[np.isfinite(aligned_ofi)], 0.75))
        if np.isfinite(aligned_ofi).sum() >= 8
        else float("inf")
    )

    out: list[MakerMarkoutRegime] = []
    for h_ms in avail:
        lbl = horizon_label(h_ms)
        fwd_col = f"fwd_mid_{lbl}"
        valid = joined.filter(pl.col(fwd_col).is_not_null() & (pl.col("mid_price") > 0))
        if valid.height < 10:
            continue

        d = valid["direction"].to_numpy()
        p_tr = valid["trade_price"].to_numpy()
        mid0 = valid["mid_price"].to_numpy()
        mid_h = valid[fwd_col].to_numpy()
        markout = -d * ((mid_h - p_tr) / mid0) * 10_000.0

        vol = valid["realized_vol_5s_bps"].fill_null(0.0).to_numpy()
        al_ofi = d * valid["ofi_l5_1s"].fill_null(0.0).to_numpy()

        regime_masks = {
            "All Fills": np.ones(valid.height, dtype=bool),
            "Toxic Aligned OFI (Top 25%)": al_ofi >= ofi_toxic_thresh,
            "High Volatility (Top 25%)": vol >= vol_high_thresh,
            "Calm / Non-Toxic": (al_ofi < ofi_toxic_thresh) & (vol < vol_high_thresh),
        }
        for reg_name, mask in regime_masks.items():
            n_tr = int(np.sum(mask))
            if n_tr < 5:
                continue
            vals = markout[mask]
            out.append(
                MakerMarkoutRegime(
                    regime=reg_name,
                    horizon_ms=h_ms,
                    horizon=lbl,
                    n_trades=n_tr,
                    mean_markout_bps=float(np.mean(vals)),
                    std_err_bps=float(np.std(vals, ddof=1) / math.sqrt(n_tr)) if n_tr > 1 else 0.0,
                )
            )
    return out
