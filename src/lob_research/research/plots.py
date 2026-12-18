"""Publication-grade Matplotlib visualizations for the Microstructure Atlas."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lob_research.research.models import ModelLadderOutput
from lob_research.research.studies import (
    HorizonDecayPoint,
    HypothesisQuadrantResult,
    JumpTrajectoryPoint,
    MakerMarkoutRegime,
)


def plot_ofi_decay_curve(
    symbol: str,
    ofi_l1_points: list[HorizonDecayPoint],
    ofi_l5_points: list[HorizonDecayPoint],
    out_path: Path,
) -> Path | None:
    """Plot OFI HAC t-stat and OOS Information Coefficient decay across horizons."""
    if not ofi_l1_points and not ofi_l5_points:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    for label, pts, marker in (
        ("OFI L1 (norm)", ofi_l1_points, "o"),
        ("OFI L5 (norm)", ofi_l5_points, "s"),
    ):
        if not pts:
            continue
        x = np.arange(len(pts))
        labels = [p.horizon for p in pts]
        t_vals = [p.hac.t_stat_hac for p in pts]
        ics = [p.ic_oos for p in pts]

        ax1.plot(x, t_vals, marker=marker, linewidth=2, label=label)
        ax2.plot(x, ics, marker=marker, linewidth=2, label=label)
        ax1.set_xticks(x, labels)
        ax2.set_xticks(x, labels)

    ax1.axhline(1.96, color="gray", linestyle="--", linewidth=1, label="p=0.05 (|t|=1.96)")
    ax1.axhline(-1.96, color="gray", linestyle="--", linewidth=1)
    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_title(f"{symbol}: HAC t-Statistic Across Horizons")
    ax1.set_xlabel("Prediction Horizon")
    ax1.set_ylabel("Newey-West t-stat")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_title(f"{symbol}: Out-of-Sample Correlation (IC)")
    ax2.set_xlabel("Prediction Horizon")
    ax2.set_ylabel("OOS Pearson IC")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_hypothesis_quadrant(
    symbol: str,
    points: list[HypothesisQuadrantResult],
    out_path: Path,
) -> Path | None:
    """Plot P(Mid Move Up) for Buy OFI Up + Ask Liquidity Down vs Other periods."""
    if not points:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(points))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.2))

    p_hyp = [p.p_up_hypothesis * 100.0 for p in points]
    p_oth = [p.p_up_other * 100.0 for p in points]
    ax.bar(x - width / 2, p_hyp, width, label="Buy OFI > 0 & Ask OFI < 0", color="#1f77b4")
    ax.bar(x + width / 2, p_oth, width, label="All Other Intervals", color="#aec7e8")

    ax.set_xticks(x, [p.horizon for p in points])
    ax.set_ylabel("P(Mid Price Increases) [%]")
    ax.set_xlabel("Forward Horizon")
    ax.set_title(f"{symbol}: Buy-Flow + Ask-Depletion Upward Probability Lift")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_jump_event_study(
    symbol: str,
    points: list[JumpTrajectoryPoint],
    out_path: Path,
) -> Path | None:
    """Plot relative L5 depth, spread (bps), and directional OFI around mid-price jumps."""
    if not points:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_sec = [p.offset_ms / 1000.0 for p in points]
    n_ev = points[0].n_events

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.2), sharex=True)
    axes[0].plot(t_sec, [p.rel_depth_l5 for p in points], color="#2ca02c", linewidth=2)
    axes[0].axhline(1.0, color="gray", linestyle="--", linewidth=0.9)
    axes[0].set_ylabel("Rel L5 Depth")
    axes[0].set_title(f"{symbol}: Liquidity & Order Flow Around |Jump| >= 3σ (n={n_ev})")
    axes[0].grid(alpha=0.25)

    axes[1].plot(t_sec, [p.spread_bps for p in points], color="#d62728", linewidth=2)
    axes[1].set_ylabel("Spread (bps)")
    axes[1].grid(alpha=0.25)

    axes[2].plot(t_sec, [p.signed_ofi_l5 for p in points], color="#1f77b4", linewidth=2)
    axes[2].axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    axes[2].set_ylabel("Jump-Signed OFI L5")
    axes[2].set_xlabel("Time Relative to Jump (seconds)")
    axes[2].grid(alpha=0.25)

    for ax in axes:
        ax.axvline(0.0, color="black", linestyle=":", linewidth=1.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_maker_markouts(
    symbol: str,
    markouts: list[MakerMarkoutRegime],
    out_path: Path,
) -> Path | None:
    """Plot passive maker markout PnL curves across toxic vs benign regimes."""
    if not markouts:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    regimes = list(dict.fromkeys(m.regime for m in markouts))
    horizons = sorted({m.horizon_ms for m in markouts})
    h_labels = {m.horizon_ms: m.horizon for m in markouts}

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for regime in regimes:
        pts = {m.horizon_ms: m for m in markouts if m.regime == regime}
        xs = [i for i, h in enumerate(horizons) if h in pts]
        ys = [pts[horizons[i]].mean_markout_bps for i in xs]
        if xs:
            ax.plot(xs, ys, marker="o", linewidth=2, label=regime)

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(horizons)), [h_labels[h] for h in horizons])
    ax.set_xlabel("Post-Fill Horizon")
    ax.set_ylabel("Mean Passive Maker Markout (bps)")
    ax.set_title(f"{symbol}: Passive Liquidity Provision Markout (Adverse Selection)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_model_comparison(
    symbol: str,
    ladder_1s: ModelLadderOutput,
    ladder_5s: ModelLadderOutput,
    out_path: Path,
) -> Path | None:
    """Plot OOS R^2 (regression) and OOS ROC-AUC (classification) across model families."""
    if not ladder_1s.regressors and not ladder_5s.regressors:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    reg_names = [r.model_name for r in ladder_1s.regressors if r.model_name != "LinearRegression"]
    x = np.arange(len(reg_names))
    w = 0.35
    r2_1s = [
        next((r.r2_oos for r in ladder_1s.regressors if r.model_name == n), 0.0)
        for n in reg_names
    ]
    r2_5s = [
        next((r.r2_oos for r in ladder_5s.regressors if r.model_name == n), 0.0)
        for n in reg_names
    ]
    if reg_names:
        ax1.bar(x - w / 2, r2_1s, w, label="1s Horizon", color="#1f77b4")
        ax1.bar(x + w / 2, r2_5s, w, label="5s Horizon", color="#ff7f0e")
        ax1.axhline(0.0, color="black", linewidth=0.9)
        ax1.set_xticks(x, reg_names, rotation=12, fontsize=8)
        ax1.set_ylabel("Out-of-Sample R²")
        ax1.set_title(f"{symbol}: Regression OOS R² (Ridge vs RF vs LGBM)")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.25)

    cls_names = [c.model_name for c in ladder_1s.classifiers]
    xc = np.arange(len(cls_names))
    auc_1s = [
        next((c.auc_oos for c in ladder_1s.classifiers if c.model_name == n), 0.5)
        for n in cls_names
    ]
    auc_5s = [
        next((c.auc_oos for c in ladder_5s.classifiers if c.model_name == n), 0.5)
        for n in cls_names
    ]
    if cls_names:
        ax2.bar(xc - w / 2, auc_1s, w, label="1s Horizon", color="#2ca02c")
        ax2.bar(xc + w / 2, auc_5s, w, label="5s Horizon", color="#9467bd")
        ax2.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Random (0.50)")
        ax2.set_xticks(xc, cls_names, rotation=12, fontsize=8)
        ax2.set_ylim(0.45, max(0.8, max(auc_1s + auc_5s) + 0.05))
        ax2.set_ylabel("Out-of-Sample ROC-AUC")
        ax2.set_title(f"{symbol}: Directional Classification OOS AUC")
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_cross_symbol_comparison(
    decay_by_symbol: dict[str, list[HorizonDecayPoint]],
    ladders_1s: dict[str, ModelLadderOutput],
    out_path: Path,
) -> Path | None:
    """Plot cross-symbol OFI IC decay curve and 1s OOS model R^2 side by side."""
    if not decay_by_symbol:
        return None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for sym, pts in decay_by_symbol.items():
        if not pts:
            continue
        xs = np.arange(len(pts))
        ax1.plot(xs, [p.ic_oos for p in pts], marker="o", linewidth=2, label=f"{sym} OFI L1")
        ax1.set_xticks(xs, [p.horizon for p in pts])

    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_title("Cross-Regime Signal Decay: OOS Information Coefficient")
    ax1.set_xlabel("Prediction Horizon")
    ax1.set_ylabel("OOS Pearson IC")
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.25)

    symbols = list(ladders_1s.keys())
    model_names = ["Ridge(alpha=10)", "RandomForestRegressor", "LGBMRegressor"]
    x = np.arange(len(model_names))
    w = 0.35
    for idx, sym in enumerate(symbols[:2]):
        ladder = ladders_1s[sym]
        vals = [
            next((r.r2_oos for r in ladder.regressors if r.model_name == m), 0.0)
            for m in model_names
        ]
        offset = (idx - 0.5) * w
        ax2.bar(x + offset, vals, w, label=sym)

    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x, ["Ridge", "Random Forest", "LightGBM"])
    ax2.set_ylabel("Out-of-Sample R² (1s)")
    ax2.set_title("1s Return Prediction: Linear vs Tree Models OOS")
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
