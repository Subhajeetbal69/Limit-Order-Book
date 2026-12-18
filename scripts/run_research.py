"""CLI script to run all Phase 3 empirical microstructure studies and baseline models."""

import argparse
import sys

from lob_research.config import load_settings
from lob_research.research import SymbolResearchReport, run_symbol_research


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute Q1-Q7 microstructure research studies and model benchmarks."
    )
    parser.add_argument("--config", default="config/settings.toml")
    parser.add_argument("--symbol", default=None, help="Optional single symbol")
    parser.add_argument("--grid-ms", type=int, default=100)
    return parser.parse_args()


def print_summary(rep: SymbolResearchReport) -> None:
    print(
        f"\n==================== {rep.symbol} "
        f"({rep.n_rows} rows, {rep.n_segments} seg, {rep.duration_seconds:.1f}s) ===================="
    )
    print("\n[Q1 & Q3] OFI L1 (Depth-Normalized) Decay Across Horizons:")
    for p in rep.ofi_l1_decay:
        print(
            f"  {p.horizon:<5} | n={p.hac.n_obs:<5} | slope={p.hac.slope:+.4f} "
            f"| HAC t={p.hac.t_stat_hac:+.2f} (p={p.hac.p_value_hac:.4g}) "
            f"| OOS IC={p.ic_oos:+.4f} | OOS R2={p.r2_oos:+.4f}"
        )

    print("\n[Hypothesis] Buy OFI > 0 & Ask OFI < 0 -> P(Mid Up):")
    for h in rep.hypothesis_quadrant:
        print(
            f"  {h.horizon:<5} | P(Up|Hyp)={h.p_up_hypothesis:.3f} vs "
            f"P(Up|Other)={h.p_up_other:.3f} | lift={h.lift_pct_pts:+.2f} pp "
            f"| z={h.z_stat:+.2f} (p={h.p_value:.4g})"
        )

    print("\n[Q2] Microprice vs Mid-price Forecast Accuracy:")
    for m in rep.microprice_vs_mid:
        print(
            f"  {m.horizon:<5} | RMSE improv={m.dm.rmse_improvement_pct:+.3f}% "
            f"| DM stat={m.dm.dm_stat:+.2f} (p={m.dm.p_value:.4g}) "
            f"| diff slope={m.diff_regression.slope:+.3f} (t={m.diff_regression.t_stat_hac:+.2f})"
        )

    print("\n[Q4] OBI vs OFI Across Volatility Regimes (1s horizon):")
    for r in rep.obi_volatility_regimes:
        print(
            f"  {r.regime:<8} | {r.feature:<14} | n={r.hac.n_obs:<5} "
            f"| slope={r.hac.slope:+.4f} | HAC t={r.hac.t_stat_hac:+.2f} (p={r.hac.p_value_hac:.4g})"
        )

    if rep.jump_event_study:
        n_ev = rep.jump_event_study[0].n_events
        pre = [p for p in rep.jump_event_study if -1000 <= p.offset_ms < 0]
        at_zero = next((p for p in rep.jump_event_study if p.offset_ms == 0), None)
        pre_depth = sum(p.rel_depth_l5 for p in pre) / len(pre) if pre else 1.0
        print(
            f"\n[Q5] Jump Event Study (n={n_ev} events >=3sigma): "
            f"mean rel L5 depth in [-1s,0)={pre_depth:.3f}, "
            f"spread@0={at_zero.spread_bps if at_zero else 0.0:.3f} bps"
        )

    print("\n[Q6] Market Order Imbalance Impact by Liquidity Regime (5s horizon):")
    for r in rep.market_order_regimes:
        print(
            f"  {r.regime:<28} | n={r.hac.n_obs:<5} | slope={r.hac.slope:+.4f} "
            f"| HAC t={r.hac.t_stat_hac:+.2f} (p={r.hac.p_value_hac:.4g})"
        )

    print("\n[Q7] Passive Liquidity Provider Markouts (bps):")
    for mk in rep.maker_markouts:
        print(
            f"  {mk.regime:<27} | {mk.horizon:<4} | n={mk.n_trades:<5} "
            f"| mean={mk.mean_markout_bps:+.3f} ± {mk.std_err_bps:.3f} bps"
        )

    for label, ladder in (("1s", rep.model_ladder_1s), ("5s", rep.model_ladder_5s)):
        print(f"\n[Models @ {label}] Out-of-Sample Benchmarks:")
        for reg in ladder.regressors:
            print(
                f"  REG {reg.model_name:<22} | R2_train={reg.r2_train:+.4f} "
                f"| R2_OOS={reg.r2_oos:+.4f} | IC_OOS={reg.ic_oos:+.4f} "
                f"| RMSE={reg.rmse_oos:.4f} (zero={reg.rmse_zero_baseline:.4f})"
            )
        for cls in ladder.classifiers:
            print(
                f"  CLS {cls.model_name:<22} | AUC_train={cls.auc_train:.4f} "
                f"| AUC_OOS={cls.auc_oos:.4f} | BalAcc={cls.balanced_acc_oos:.4f} "
                f"| LogLoss={cls.log_loss_oos:.4f} (dummy={cls.dummy_log_loss_oos:.4f})"
            )

    print("\nSaved figures:", rep.figure_paths)


def main() -> int:
    args = parse_args()
    settings = load_settings(args.config)
    symbols = (args.symbol.upper(),) if args.symbol else settings.market.symbols
    for sym in symbols:
        try:
            rep = run_symbol_research(
                sym,
                raw_dir=settings.storage.raw_dir,
                processed_dir=settings.storage.processed_dir,
                grid_ms=args.grid_ms,
            )
        except FileNotFoundError as exc:
            print(f"{sym}: {exc}")
            continue
        print_summary(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
