"""Tests for forward targets, purged splits, HAC inference, studies, and model ladder."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from lob_research.features import build_feature_dataset
from lob_research.ingestion import RawTapeRecord, TapeWriter
from lob_research.research import (
    add_forward_targets,
    diebold_mariano_test,
    generate_atlas_report,
    hac_univariate_ols,
    purged_time_split,
    run_symbol_research,
    study_buy_flow_ask_depletion,
    study_microprice_vs_midprice,
    study_ofi_signal_decay,
)


def test_forward_targets_and_purged_split_block_cross_segment_leakage() -> None:
    # Segment 0: 5 rows (ts 100..500), Segment 1: 5 rows (ts 1000..1400)
    rows = []
    for i in range(5):
        rows.append({"segment_id": 0, "ts_ms": (i + 1) * 100, "mid_price": 100.0 + i})
    for i in range(5):
        rows.append({"segment_id": 1, "ts_ms": 1000 + i * 100, "mid_price": 200.0 + i})
    df = pl.DataFrame(rows)

    targeted = add_forward_targets(df, horizons_ms=(100, 200), grid_ms=100)
    # Last row of segment 0 (ts=500) must have null forward target (does NOT leak into seg 1)
    assert targeted[4, "fwd_ret_100ms_bps"] is None
    assert targeted[3, "fwd_ret_200ms_bps"] is None
    assert targeted[0, "fwd_ret_100ms_bps"] == pytest.approx(100.0)  # (101 - 100)/100 * 1e4

    train_df, test_df = purged_time_split(targeted, train_frac=0.7, embargo_ms=300)
    assert int(train_df["ts_ms"].max()) + 300 <= int(test_df["ts_ms"].min())


def test_hac_ols_and_diebold_mariano_detect_true_signal() -> None:
    rng = np.random.default_rng(7)
    n = 300
    x = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 0.2, size=n)
    y = 0.5 * x + noise

    res = hac_univariate_ols(x, y, maxlags=5)
    assert res.slope == pytest.approx(0.5, abs=0.08)
    assert res.t_stat_hac > 5.0
    assert res.p_value_hac < 1e-4

    # Forecast B (microprice) tracks future mid better than forecast A (mid)
    mid = 100.0 + np.cumsum(rng.normal(0.0, 0.05, size=n))
    signal = rng.normal(0.0, 0.1, size=n)
    actual_fwd = mid + signal + rng.normal(0.0, 0.02, size=n)
    micro = mid + 0.8 * signal
    dm = diebold_mariano_test(actual_fwd, forecast_a=mid, forecast_b=micro, maxlags=5)
    assert dm.rmse_b < dm.rmse_a
    assert dm.dm_stat > 5.0
    assert dm.p_value < 1e-4


def test_end_to_end_research_suite_on_synthetic_tape(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    fig_dir = tmp_path / "figures"
    res_dir = tmp_path / "results"

    rng = np.random.default_rng(42)
    t0_ns = 1_700_000_000_000_000_000
    mid = 100.0

    with TapeWriter(raw_dir) as writer:
        writer.write(
            RawTapeRecord(
                "rest_snapshot",
                "BTCUSDT",
                t0_ns,
                {"lastUpdateId": 100, "bids": [["99.95", "10"]], "asks": [["100.05", "10"]]},
            )
        )
        uid = 101
        prev_bid = 99.95
        prev_ask = 100.05
        for step in range(250):
            ts_ns = t0_ns + (step + 1) * 100_000_000
            imbalance = float(rng.normal(0, 1))
            bid_qty = max(1.0, 10.0 + 4.0 * imbalance)
            ask_qty = max(1.0, 10.0 - 4.0 * imbalance)
            mid += 0.02 * imbalance + float(rng.normal(0, 0.005))
            bid = round(mid - 0.05, 2)
            ask = round(mid + 0.05, 2)

            bid_updates = [[f"{bid:.2f}", f"{bid_qty:.2f}"]]
            if bid != prev_bid:
                bid_updates.append([f"{prev_bid:.2f}", "0.00"])
            ask_updates = [[f"{ask:.2f}", f"{ask_qty:.2f}"]]
            if ask != prev_ask:
                ask_updates.append([f"{prev_ask:.2f}", "0.00"])
            prev_bid, prev_ask = bid, ask

            writer.write(
                RawTapeRecord(
                    "ws_depth",
                    "BTCUSDT",
                    ts_ns,
                    {
                        "e": "depthUpdate",
                        "E": ts_ns // 1_000_000,
                        "s": "BTCUSDT",
                        "U": uid,
                        "u": uid,
                        "b": bid_updates,
                        "a": ask_updates,
                    },
                )
            )
            uid += 1
            if step % 3 == 0:
                is_sell = imbalance < 0
                writer.write(
                    RawTapeRecord(
                        "ws_trade",
                        "BTCUSDT",
                        ts_ns + 5_000_000,
                        {
                            "e": "trade",
                            "E": ts_ns // 1_000_000,
                            "s": "BTCUSDT",
                            "t": step + 1,
                            "p": f"{(bid if is_sell else ask):.2f}",
                            "q": "1.5",
                            "T": ts_ns // 1_000_000,
                            "m": is_sell,
                        },
                    )
                )

    df, _ = build_feature_dataset(raw_dir, proc_dir, "BTCUSDT", grid_ms=100)
    targeted = add_forward_targets(df, horizons_ms=(100, 500, 1000), grid_ms=100)
    assert study_ofi_signal_decay(targeted, horizons_ms=(100, 500, 1000), grid_ms=100)
    assert study_buy_flow_ask_depletion(targeted, horizons_ms=(100, 500, 1000))
    assert study_microprice_vs_midprice(targeted, horizons_ms=(100, 500, 1000), grid_ms=100)

    report = run_symbol_research(
        "BTCUSDT",
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        figures_dir=fig_dir,
        results_dir=res_dir,
        grid_ms=100,
        horizons_ms=(100, 500, 1000, 5000),
    )
    assert report.n_rows >= 240
    assert len(report.model_ladder_1s.regressors) == 4
    assert (res_dir / "BTCUSDT_research.json").exists()
    assert len(report.figure_paths) >= 2
    for fig_p in report.figure_paths:
        assert Path(fig_p).exists()

    atlas_path = generate_atlas_report(
        ("BTCUSDT",),
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        report_path=tmp_path / "market_microstructure_atlas.md",
        figures_dir=fig_dir,
        results_dir=res_dir,
        grid_ms=100,
    )
    assert atlas_path.exists()
    content = atlas_path.read_text(encoding="utf-8")
    assert "Market Microstructure Atlas" in content
    assert "Failed Experiments" in content
    assert (fig_dir / "cross_symbol_comparison.png").exists()
