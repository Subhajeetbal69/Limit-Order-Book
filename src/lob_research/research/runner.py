"""End-to-end empirical research orchestrator for one trading pair."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import polars as pl

from lob_research.research.models import ModelLadderOutput, run_model_ladder
from lob_research.research.plots import (
    plot_hypothesis_quadrant,
    plot_jump_event_study,
    plot_maker_markouts,
    plot_model_comparison,
    plot_ofi_decay_curve,
)
from lob_research.research.studies import (
    HorizonDecayPoint,
    HypothesisQuadrantResult,
    JumpTrajectoryPoint,
    MakerMarkoutRegime,
    MicropriceHorizonResult,
    RegimeEffectPoint,
    study_adverse_selection_markouts,
    study_buy_flow_ask_depletion,
    study_liquidity_depletion_before_jumps,
    study_market_order_informativeness,
    study_microprice_vs_midprice,
    study_obi_by_volatility_regime,
    study_ofi_signal_decay,
)
from lob_research.research.targets import DEFAULT_HORIZONS_MS, add_forward_targets


@dataclass(frozen=True, slots=True)
class SymbolResearchReport:
    """Complete Phase 3 empirical output for a single symbol."""

    symbol: str
    n_rows: int
    n_segments: int
    duration_seconds: float
    ofi_l1_decay: list[HorizonDecayPoint]
    ofi_l5_decay: list[HorizonDecayPoint]
    hypothesis_quadrant: list[HypothesisQuadrantResult]
    microprice_vs_mid: list[MicropriceHorizonResult]
    obi_volatility_regimes: list[RegimeEffectPoint]
    jump_event_study: list[JumpTrajectoryPoint]
    market_order_regimes: list[RegimeEffectPoint]
    maker_markouts: list[MakerMarkoutRegime]
    model_ladder_1s: ModelLadderOutput
    model_ladder_5s: ModelLadderOutput
    figure_paths: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_symbol_research(
    symbol: str,
    *,
    raw_dir: Path | str,
    processed_dir: Path | str,
    figures_dir: Path | str = Path("report/figures"),
    results_dir: Path | str = Path("report/results"),
    grid_ms: int = 100,
    horizons_ms: tuple[int, ...] = DEFAULT_HORIZONS_MS,
) -> SymbolResearchReport:
    """Load processed feature Parquet, execute Q1-Q7 + ML ladder, and save JSON + plots."""
    sym = symbol.upper()
    parquet_path = Path(processed_dir) / f"{sym}_features_{grid_ms}ms.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {parquet_path}")

    df = pl.read_parquet(parquet_path)
    df_targets = add_forward_targets(df, horizons_ms=horizons_ms, grid_ms=grid_ms)

    n_rows = df_targets.height
    n_segments = df_targets["segment_id"].n_unique() if n_rows > 0 else 0
    duration_s = (
        (int(df_targets["ts_ms"].max()) - int(df_targets["ts_ms"].min())) / 1000.0
        if n_rows > 1
        else 0.0
    )

    ofi_l1_decay = study_ofi_signal_decay(
        df_targets,
        horizons_ms=horizons_ms,
        grid_ms=grid_ms,
        feature_col="ofi_l1_1s_norm",
    )
    ofi_l5_decay = study_ofi_signal_decay(
        df_targets,
        horizons_ms=horizons_ms,
        grid_ms=grid_ms,
        feature_col="ofi_l5_1s_norm",
    )
    hyp_quad = study_buy_flow_ask_depletion(df_targets, horizons_ms=horizons_ms)
    micro_res = study_microprice_vs_midprice(
        df_targets,
        horizons_ms=horizons_ms,
        grid_ms=grid_ms,
    )
    vol_regimes = study_obi_by_volatility_regime(
        df_targets,
        horizon_ms=1000,
        grid_ms=grid_ms,
    )
    jump_study = study_liquidity_depletion_before_jumps(
        df_targets,
        jump_sigma=3.0,
        window_steps=max(5, round(3000 / grid_ms)),
        grid_ms=grid_ms,
    )
    mo_regimes = study_market_order_informativeness(
        df_targets,
        horizon_ms=5000,
        grid_ms=grid_ms,
    )
    markouts = study_adverse_selection_markouts(
        raw_dir,
        sym,
        df_targets,
        horizons_ms=(500, 1000, 5000, 10_000),
        grid_ms=grid_ms,
    )
    ladder_1s = run_model_ladder(df_targets, target_horizon_ms=1000)
    ladder_5s = run_model_ladder(df_targets, target_horizon_ms=5000)

    fig_dir = Path(figures_dir)
    fig_candidates = [
        plot_ofi_decay_curve(sym, ofi_l1_decay, ofi_l5_decay, fig_dir / f"{sym}_decay_curve.png"),
        plot_hypothesis_quadrant(sym, hyp_quad, fig_dir / f"{sym}_hypothesis_quadrant.png"),
        plot_jump_event_study(sym, jump_study, fig_dir / f"{sym}_jump_event_study.png"),
        plot_maker_markouts(sym, markouts, fig_dir / f"{sym}_adverse_selection_markouts.png"),
        plot_model_comparison(sym, ladder_1s, ladder_5s, fig_dir / f"{sym}_model_comparison.png"),
    ]
    saved_figs = [str(p) for p in fig_candidates if p is not None]

    report = SymbolResearchReport(
        symbol=sym,
        n_rows=n_rows,
        n_segments=n_segments,
        duration_seconds=duration_s,
        ofi_l1_decay=ofi_l1_decay,
        ofi_l5_decay=ofi_l5_decay,
        hypothesis_quadrant=hyp_quad,
        microprice_vs_mid=micro_res,
        obi_volatility_regimes=vol_regimes,
        jump_event_study=jump_study,
        market_order_regimes=mo_regimes,
        maker_markouts=markouts,
        model_ladder_1s=ladder_1s,
        model_ladder_5s=ladder_5s,
        figure_paths=saved_figs,
    )

    res_dir = Path(results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    json_path = res_dir / f"{sym}_research.json"
    json_path.write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
    return report
