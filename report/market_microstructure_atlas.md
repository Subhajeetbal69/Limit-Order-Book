# Market Microstructure Atlas: An Empirical Study of Order Flow, Liquidity and Short-Term Price Formation

*Generated deterministically from reconstructed Binance Spot L2 order books and trade tapes (2026-12-18 18:44 UTC).*

---

## Executive Summary

This study reconstructs synchronized Level-2 limit order books from Binance Spot WebSocket feeds (`@depth@100ms` + `@trade` + REST `/api/v3/depth`) across the target liquidity regimes to test how order flow, static imbalance, and liquidity depletion drive short-term price formation.

Key empirical conclusions:
1. **OFI predicts short-term returns across liquidity regimes:** `BTCUSDT` peaks in OOS IC at `100ms` (`IC = +0.1549`, `HAC t = +17.91`); `LINKUSDT` peaks in OOS IC at `5s` (`IC = +0.2407`, `HAC t = +7.49`).
2. **Buy-flow + ask-depletion hypothesis is confirmed:** `BTCUSDT` `+19.35 pp` at `1s` (`z = +29.59`); `LINKUSDT` `+13.50 pp` at `10s` (`z = +16.87`).
3. **Microprice vs. Mid-price depends on spread discreteness:** `BTCUSDT` best `+0.106%` @ `100ms` (`DM = +4.91`), worst `+0.002%` @ `60s`; `LINKUSDT` best `+5.931%` @ `1s` (`DM = +7.64`), worst `-53.837%` @ `100ms`.
4. **Passive liquidity provision faces persistent adverse selection:** Top-of-book passive fills mark out negatively across horizons, with toxic aligned-OFI periods suffering the sharpest short-term losses on tight-spread books.
5. **Regularized linear models match or outperform GBDT out-of-sample:** `BTCUSDT` 1s `Ridge` OOS $R^2 = +0.1028$ vs `LGBM` OOS $R^2 = +0.0005$; `LINKUSDT` 1s `Ridge` OOS $R^2 = +0.0991$ vs `LGBM` OOS $R^2 = +0.0616$.

---

## 1. Data Engineering & Book Reconstruction Audit

Every raw WebSocket frame (`ws_depth`, `ws_trade`), REST snapshot (`rest_snapshot`), and session boundary (`sync_marker`) is recorded unmodified to hourly Zstd-compressed JSONL tapes before deterministic offline replay through `BookSynchronizer`.

- **Synchronization Invariants:** Strict Binance bridge (`U <= lastUpdateId + 1 <= u`), strict sequence continuity (`U == prev_u + 1`), non-crossed spread (`best_bid < best_ask`), and `segment_id` isolation across session breaks.
- **Zero-Lookahead Grid:** Synchronized book states and trades are sampled onto a causal `100ms` grid where static state features reflect $\le t$ and flow features aggregate $(t - 100\text{ms}, t]$.

| Symbol | Raw Records | Depth Applied | Synced Trades | Gaps / Resyncs | Grid Rows (100ms) | Mean Spread (bps) | Mean Eff. Spread (bps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BTCUSDT` | 94,123 | 18,559 | 75,473 (99.90%) | 0 / 0 | 18,577 (2 seg) | 0.0023 | 0.170 |
| `LINKUSDT` | 10,489 | 8,460 | 2,018 (100.00%) | 0 / 0 | 18,562 (2 seg) | 1.2899 | 1.665 |

Notice the structural contrast: `BTCUSDT` has a mean quoted spread of `0.0023 bps` and `75,473` synced trades, whereas `LINKUSDT` trades with a `1.2899 bps` spread (~**558x** wider in relative terms) and `2,018` synced trades.

---

## 2. Microstructure Indicators & Inference Methodology

- **Order Book Imbalance (`OBI`):** $OBI_k = \frac{\sum_{i=1}^k Q^b_i - \sum_{i=1}^k Q^a_i}{\sum_{i=1}^k Q^b_i + \sum_{i=1}^k Q^a_i}$ for $k \in \{1, 3, 5, 10\}$ plus exponentially decayed `obi_weighted`.
- **Microprice:** $Microprice = \frac{Ask_1 Q^b_1 + Bid_1 Q^a_1}{Q^b_1 + Q^a_1}$, satisfying $Microprice - Mid = \frac{Spread}{2} \cdot OBI_1$.
- **Order Flow Imbalance (`OFI`, Cont, Kukanov & Stoikov 2014):** Piecewise changes $e_n^b, e_n^a$ tracking price improvements, same-price queue additions/cancellations, and price-level depletions, normalized by trailing 5s average depth (`ofi_l1_1s_norm`).
- **Autocorrelation & Split Discipline:** Because forward returns overlap on a `100ms` grid, all OLS $t$-statistics use **Newey-West (HAC)** standard errors (`maxlags = h / 100ms`), forecast comparisons use the **Diebold-Mariano** test, and train/test splits use chronological **embargo buffers** (`>= h`).

---

## 3. Empirical Findings

![Cross-Symbol Comparison](figures/cross_symbol_comparison.png)

### BTCUSDT Empirical Analysis

#### Q1 & Q3: OFI Predictability and Signal Decay

| Horizon | $N$ | OFI L1 Slope (bps) | OFI L1 HAC $t$ ($p$) | OFI L1 OOS IC | OFI L1 OOS $R^2$ | OFI L5 HAC $t$ | OFI L5 OOS IC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100ms | 18,575 | +0.0080 | +17.91 (9.89e-72) | +0.1549 | +0.0237 | +16.60 | +0.1442 |
| 500ms | 18,567 | +0.0237 | +12.36 (4.37e-35) | +0.1431 | +0.0173 | +11.43 | +0.1324 |
| 1s | 18,557 | +0.0335 | +9.75 (1.78e-22) | +0.1351 | +0.0150 | +9.20 | +0.1304 |
| 5s | 18,477 | +0.0469 | +3.74 (0.0002) | +0.0942 | +0.0072 | +3.59 | +0.0913 |
| 10s | 18,377 | +0.0491 | +2.81 (0.0050) | +0.0560 | -0.0018 | +2.56 | +0.0516 |
| 30s | 17,977 | +0.0588 | +2.13 (0.0334) | +0.0428 | -0.0141 | +2.12 | +0.0443 |
| 60s | 17,389 | +0.0758 | +1.89 (0.0593) | +0.0291 | -0.0239 | +1.70 | +0.0250 |

![BTCUSDT OFI Signal Decay](figures/BTCUSDT_decay_curve.png)

#### Core Hypothesis: Buy OFI Increasing & Ask Liquidity Decreasing

| Horizon | $N_{\text{hyp}}$ / $N$ | $P(\text{Up} \mid \text{Hyp})$ | $P(\text{Up} \mid \text{Other})$ | Lift (pp) | $z$-stat ($p$) | Logit Interaction $\beta_{\text{int}}$ ($p$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100ms | 7,401 / 18,575 | 11.12% | 2.01% | +9.11 | +26.33 (0.00e+00) | -0.0821 (0.2324) |
| 500ms | 7,397 / 18,567 | 27.02% | 9.88% | +17.14 | +30.65 (0.00e+00) | +0.1236 (0.0279) |
| 1s | 7,393 / 18,557 | 37.17% | 17.83% | +19.35 | +29.59 (0.00e+00) | +0.1715 (0.0001) |
| 5s | 7,347 / 18,477 | 55.98% | 44.47% | +11.51 | +15.31 (0.00e+00) | +0.1127 (0.0007) |
| 10s | 7,292 / 18,377 | 55.99% | 49.55% | +6.44 | +8.55 (0.00e+00) | +0.0326 (0.2961) |
| 30s | 7,167 / 17,977 | 54.49% | 54.07% | +0.42 | +0.55 (0.5840) | +0.0641 (0.0392) |
| 60s | 6,968 / 17,389 | 50.22% | 48.84% | +1.37 | +1.77 (0.0763) | +0.0636 (0.0655) |

![BTCUSDT Hypothesis Lift](figures/BTCUSDT_hypothesis_quadrant.png)

#### Q2: Microprice vs. Mid-Price as Fair-Value Estimate

| Horizon | $N$ | RMSE Gain vs Mid | Diebold-Mariano $t$ ($p$) | Return Slope on $(\text{Micro}-\text{Mid})$ | HAC $t$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100ms | 18,575 | +0.106% | +4.91 (9.26e-07) | +9.931 | +2.88 |
| 500ms | 18,567 | +0.050% | +9.04 (0.00e+00) | +30.772 | +3.13 |
| 1s | 18,557 | +0.030% | +9.31 (0.00e+00) | +41.359 | +3.17 |
| 5s | 18,477 | +0.008% | +5.35 (8.93e-08) | +67.026 | +3.09 |
| 10s | 18,377 | +0.005% | +3.93 (8.39e-05) | +85.378 | +3.09 |
| 30s | 17,977 | +0.002% | +2.89 (0.0038) | +149.504 | +2.66 |
| 60s | 17,389 | +0.002% | +3.63 (0.0003) | +240.598 | +2.62 |

#### Q4: Static OBI vs. Flow OFI Across Volatility Regimes (1s Horizon)

| Volatility Regime | Feature | $N$ | Slope (bps) | HAC $t$-stat | $p$-value |
| --- | --- | ---: | ---: | ---: | ---: |
| Low Vol | `obi_l1` | 6,190 | +0.3665 | +8.97 | 2.92e-19 |
| Low Vol | `ofi_l1_1s_norm` | 6,190 | +0.0358 | +4.86 | 1.18e-06 |
| Med Vol | `obi_l1` | 6,179 | +0.4780 | +11.88 | 1.50e-32 |
| Med Vol | `ofi_l1_1s_norm` | 6,179 | +0.0362 | +7.46 | 8.33e-14 |
| High Vol | `obi_l1` | 6,184 | +0.4827 | +11.14 | 7.74e-29 |
| High Vol | `ofi_l1_1s_norm` | 6,184 | +0.0292 | +5.28 | 1.27e-07 |

#### Q5: Liquidity & Order Flow Around Large Mid-Price Jumps ($|\Delta r| \ge 3\sigma$)

Detected `17` non-overlapping $\ge 3\sigma$ jump events. Mean relative L5 depth in `[-1s, 0)` was `2.068x` baseline and mean spread at `t=0` was `0.0097 bps`.

![BTCUSDT Jump Event Study](figures/BTCUSDT_jump_event_study.png)

#### Q6: Market Order Imbalance Impact Across Liquidity Regimes (5s Horizon)

| Liquidity Regime | Feature | $N$ | Slope (bps) | HAC $t$-stat | $p$-value |
| --- | --- | ---: | ---: | ---: | ---: |
| Thin Book (<= med depth) | `trade_imbalance_1s` | 8,017 | +0.1262 | +1.67 | 0.0951 |
| Thick Book (> med depth) | `trade_imbalance_1s` | 8,017 | +0.3276 | +3.74 | 0.0002 |
| Wide Spread (>= med spread) | `trade_imbalance_1s` | 8,018 | +0.2807 | +3.04 | 0.0024 |
| Tight Spread (< med spread) | `trade_imbalance_1s` | 8,016 | +0.1678 | +2.03 | 0.0423 |

#### Q7: Passive Liquidity Provision Markouts & Adverse Selection

| Regime | Horizon | $N_{\text{trades}}$ | Mean Maker Markout (bps) | Std Err (bps) |
| --- | --- | ---: | ---: | ---: |
| All Fills | 500ms | 75,372 | -0.794 | 0.003 |
| Toxic Aligned OFI (Top 25%) | 500ms | 18,781 | -0.881 | 0.007 |
| High Volatility (Top 25%) | 500ms | 18,851 | -0.839 | 0.008 |
| Calm / Non-Toxic | 500ms | 43,370 | -0.741 | 0.004 |
| All Fills | 1s | 75,319 | -0.868 | 0.004 |
| Toxic Aligned OFI (Top 25%) | 1s | 18,781 | -0.956 | 0.009 |
| High Volatility (Top 25%) | 1s | 18,851 | -0.809 | 0.009 |
| Calm / Non-Toxic | 1s | 43,317 | -0.844 | 0.006 |
| All Fills | 5s | 75,102 | -0.914 | 0.008 |
| Toxic Aligned OFI (Top 25%) | 5s | 18,774 | -0.974 | 0.018 |
| High Volatility (Top 25%) | 5s | 18,851 | -0.671 | 0.018 |
| Calm / Non-Toxic | 5s | 43,107 | -0.951 | 0.011 |
| All Fills | 10s | 74,488 | -0.996 | 0.013 |
| Toxic Aligned OFI (Top 25%) | 10s | 18,473 | -0.946 | 0.025 |
| High Volatility (Top 25%) | 10s | 18,607 | -0.556 | 0.028 |
| Calm / Non-Toxic | 10s | 43,004 | -1.105 | 0.016 |

![BTCUSDT Adverse Selection Markouts](figures/BTCUSDT_adverse_selection_markouts.png)

#### BTCUSDT Predictive Modeling Benchmarks (1s and 5s Horizons)

**Horizon: 1s**

**Regression (`fwd_ret_bps`)**

| Model | $R^2_{\text{train}}$ | $R^2_{\text{OOS}}$ | OOS IC | OOS RMSE (Zero Base) | Top Features |
| --- | ---: | ---: | ---: | ---: | --- |
| LinearRegression | +0.1088 | +0.1036 | +0.3229 | 0.8878 (0.9377) | `obi_l1` (0.43), `obi_weighted` (0.36), `obi_l5` (0.07) |
| Ridge(alpha=10) | +0.1086 | +0.1028 | +0.3217 | 0.8882 (0.9377) | `obi_l1` (0.50), `obi_weighted` (0.22), `ofi_l1_1s_norm` (0.08) |
| RandomForestRegressor | +0.1932 | +0.1039 | +0.3233 | 0.8876 (0.9377) | `microprice_diff_bps` (0.33), `obi_l1` (0.27), `obi_l5` (0.12) |
| LGBMRegressor | +0.2627 | +0.0005 | +0.2641 | 0.9375 (0.9377) | `spread_bps` (0.22), `realized_vol_5s_bps` (0.21), `trade_imbalance_1s` (0.08) |

**Directional Classification (`Mid Up`)**

| Model | $\text{AUC}_{\text{train}}$ | $\text{AUC}_{\text{OOS}}$ | Balanced Acc | OOS LogLoss (Dummy) | Top Features |
| --- | ---: | ---: | ---: | ---: | --- |
| LogisticRegression | 0.7379 | 0.7106 | 0.5527 | 0.5126 (0.5663) | `obi_l1` (0.30), `obi_l5` (0.18), `obi_weighted` (0.13) |
| RandomForestClassifier | 0.7860 | 0.7202 | 0.5664 | 0.5104 (0.5663) | `obi_weighted` (0.24), `obi_l5` (0.20), `obi_l1` (0.16) |
| LGBMClassifier | 0.8390 | 0.7052 | 0.5622 | 0.5192 (0.5663) | `spread_bps` (0.19), `realized_vol_5s_bps` (0.16), `obi_l5` (0.10) |

**Horizon: 5s**

**Regression (`fwd_ret_bps`)**

| Model | $R^2_{\text{train}}$ | $R^2_{\text{OOS}}$ | OOS IC | OOS RMSE (Zero Base) | Top Features |
| --- | ---: | ---: | ---: | ---: | --- |
| LinearRegression | +0.0528 | +0.0459 | +0.2176 | 2.1292 (2.1799) | `obi_l1` (0.41), `obi_weighted` (0.40), `obi_l5` (0.08) |
| Ridge(alpha=10) | +0.0525 | +0.0477 | +0.2212 | 2.1272 (2.1799) | `obi_l1` (0.48), `obi_weighted` (0.30), `realized_vol_5s_bps` (0.05) |
| RandomForestRegressor | +0.1883 | +0.0419 | +0.2242 | 2.1337 (2.1799) | `realized_vol_5s_bps` (0.26), `microprice_diff_bps` (0.24), `spread_bps` (0.14) |
| LGBMRegressor | +0.3894 | -0.0586 | +0.2100 | 2.2428 (2.1799) | `spread_bps` (0.44), `realized_vol_5s_bps` (0.22), `bid_ofi_l5_1s` (0.06) |

**Directional Classification (`Mid Up`)**

| Model | $\text{AUC}_{\text{train}}$ | $\text{AUC}_{\text{OOS}}$ | Balanced Acc | OOS LogLoss (Dummy) | Top Features |
| --- | ---: | ---: | ---: | ---: | --- |
| LogisticRegression | 0.6250 | 0.5970 | 0.5764 | 0.6792 (0.6928) | `obi_weighted` (0.41), `obi_l1` (0.37), `obi_l5` (0.10) |
| RandomForestClassifier | 0.7323 | 0.6102 | 0.5843 | 0.6716 (0.6928) | `obi_l5` (0.19), `obi_l1` (0.14), `obi_weighted` (0.13) |
| LGBMClassifier | 0.8605 | 0.5975 | 0.5753 | 0.7052 (0.6928) | `spread_bps` (0.38), `realized_vol_5s_bps` (0.21), `obi_l5` (0.07) |

![BTCUSDT Model Comparison](figures/BTCUSDT_model_comparison.png)

---

### LINKUSDT Empirical Analysis

#### Q1 & Q3: OFI Predictability and Signal Decay

| Horizon | $N$ | OFI L1 Slope (bps) | OFI L1 HAC $t$ ($p$) | OFI L1 OOS IC | OFI L1 OOS $R^2$ | OFI L5 HAC $t$ | OFI L5 OOS IC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100ms | 18,560 | +0.0176 | +11.42 (3.19e-30) | +0.1031 | +0.0106 | +7.01 | +0.0633 |
| 500ms | 18,552 | +0.0619 | +11.00 (3.79e-28) | +0.1735 | +0.0292 | +6.16 | +0.1150 |
| 1s | 18,542 | +0.1059 | +10.15 (3.41e-24) | +0.2053 | +0.0410 | +6.16 | +0.1521 |
| 5s | 18,462 | +0.2321 | +7.49 (7.09e-14) | +0.2407 | +0.0431 | +4.51 | +0.1696 |
| 10s | 18,362 | +0.2907 | +5.94 (2.77e-09) | +0.1840 | +0.0265 | +4.11 | +0.1375 |
| 30s | 17,962 | +0.1949 | +2.33 (0.0197) | +0.0695 | -0.0051 | +1.47 | +0.0602 |
| 60s | 17,378 | +0.1674 | +1.43 (0.1528) | +0.0501 | -0.0105 | +1.13 | +0.0489 |

![LINKUSDT OFI Signal Decay](figures/LINKUSDT_decay_curve.png)

#### Core Hypothesis: Buy OFI Increasing & Ask Liquidity Decreasing

| Horizon | $N_{\text{hyp}}$ / $N$ | $P(\text{Up} \mid \text{Hyp})$ | $P(\text{Up} \mid \text{Other})$ | Lift (pp) | $z$-stat ($p$) | Logit Interaction $\beta_{\text{int}}$ ($p$) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100ms | 5,514 / 18,560 | 3.21% | 0.95% | +2.26 | +11.14 (0.00e+00) | +0.0243 (0.3252) |
| 500ms | 5,514 / 18,552 | 11.68% | 4.92% | +6.76 | +16.56 (0.00e+00) | +0.0490 (3.17e-05) |
| 1s | 5,512 / 18,542 | 19.58% | 9.29% | +10.28 | +19.45 (0.00e+00) | +0.0628 (8.99e-12) |
| 5s | 5,479 / 18,462 | 42.73% | 30.23% | +12.49 | +16.38 (0.00e+00) | +0.0254 (0.0006) |
| 10s | 5,426 / 18,362 | 52.49% | 38.98% | +13.50 | +16.87 (0.00e+00) | +0.0013 (0.8596) |
| 30s | 5,284 / 17,962 | 56.23% | 53.51% | +2.72 | +3.33 (0.0009) | -0.0024 (0.7359) |
| 60s | 5,137 / 17,378 | 57.25% | 54.77% | +2.48 | +3.01 (0.0026) | -0.0119 (0.0934) |

![LINKUSDT Hypothesis Lift](figures/LINKUSDT_hypothesis_quadrant.png)

#### Q2: Microprice vs. Mid-Price as Fair-Value Estimate

| Horizon | $N$ | RMSE Gain vs Mid | Diebold-Mariano $t$ ($p$) | Return Slope on $(\text{Micro}-\text{Mid})$ | HAC $t$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100ms | 18,560 | -53.837% | -47.91 (0.00e+00) | +0.128 | +18.68 |
| 500ms | 18,552 | +0.530% | +0.62 (0.5360) | +0.518 | +19.50 |
| 1s | 18,542 | +5.931% | +7.64 (2.22e-14) | +0.876 | +18.26 |
| 5s | 18,462 | +3.519% | +6.85 (7.65e-12) | +1.855 | +9.97 |
| 10s | 18,362 | +1.980% | +4.94 (8.00e-07) | +2.217 | +6.77 |
| 30s | 17,962 | +0.673% | +2.25 (0.0242) | +2.378 | +3.06 |
| 60s | 17,378 | +0.251% | +0.85 (0.3945) | +1.935 | +1.38 |

#### Q4: Static OBI vs. Flow OFI Across Volatility Regimes (1s Horizon)

| Volatility Regime | Feature | $N$ | Slope (bps) | HAC $t$-stat | $p$-value |
| --- | --- | ---: | ---: | ---: | ---: |
| Low Vol | `obi_l1` | 6,182 | +0.4963 | +9.00 | 2.26e-19 |
| Low Vol | `ofi_l1_1s_norm` | 6,182 | +0.1467 | +6.47 | 9.63e-11 |
| Med Vol | `obi_l1` | 6,181 | +0.5246 | +10.83 | 2.60e-27 |
| Med Vol | `ofi_l1_1s_norm` | 6,181 | +0.0697 | +4.16 | 3.20e-05 |
| High Vol | `obi_l1` | 6,175 | +0.6649 | +12.07 | 1.56e-33 |
| High Vol | `ofi_l1_1s_norm` | 6,175 | +0.1176 | +7.21 | 5.49e-13 |

#### Q5: Liquidity & Order Flow Around Large Mid-Price Jumps ($|\Delta r| \ge 3\sigma$)

Detected `4` non-overlapping $\ge 3\sigma$ jump events. Mean relative L5 depth in `[-1s, 0)` was `1.027x` baseline and mean spread at `t=0` was `1.2880 bps`.

![LINKUSDT Jump Event Study](figures/LINKUSDT_jump_event_study.png)

#### Q6: Market Order Imbalance Impact Across Liquidity Regimes (5s Horizon)

| Liquidity Regime | Feature | $N$ | Slope (bps) | HAC $t$-stat | $p$-value |
| --- | --- | ---: | ---: | ---: | ---: |
| Thin Book (<= med depth) | `trade_imbalance_1s` | 2,285 | +0.5489 | +3.58 | 0.0003 |
| Thick Book (> med depth) | `trade_imbalance_1s` | 2,285 | +0.4846 | +3.16 | 0.0016 |
| Wide Spread (>= med spread) | `trade_imbalance_1s` | 2,297 | +0.5176 | +2.77 | 0.0056 |
| Tight Spread (< med spread) | `trade_imbalance_1s` | 2,273 | +0.4962 | +3.35 | 0.0008 |

#### Q7: Passive Liquidity Provision Markouts & Adverse Selection

| Regime | Horizon | $N_{\text{trades}}$ | Mean Maker Markout (bps) | Std Err (bps) |
| --- | --- | ---: | ---: | ---: |
| All Fills | 500ms | 2,014 | -0.668 | 0.028 |
| Toxic Aligned OFI (Top 25%) | 500ms | 503 | -0.712 | 0.051 |
| High Volatility (Top 25%) | 500ms | 501 | -0.550 | 0.064 |
| Calm / Non-Toxic | 500ms | 1,202 | -0.716 | 0.035 |
| All Fills | 1s | 2,004 | -0.649 | 0.032 |
| Toxic Aligned OFI (Top 25%) | 1s | 503 | -0.609 | 0.063 |
| High Volatility (Top 25%) | 1s | 491 | -0.393 | 0.082 |
| Calm / Non-Toxic | 1s | 1,202 | -0.762 | 0.038 |
| All Fills | 5s | 1,995 | -0.707 | 0.063 |
| Toxic Aligned OFI (Top 25%) | 5s | 503 | -0.583 | 0.104 |
| High Volatility (Top 25%) | 5s | 482 | -0.263 | 0.141 |
| Calm / Non-Toxic | 5s | 1,202 | -0.837 | 0.082 |
| All Fills | 10s | 1,993 | -0.970 | 0.088 |
| Toxic Aligned OFI (Top 25%) | 10s | 502 | -0.621 | 0.160 |
| High Volatility (Top 25%) | 10s | 482 | -1.013 | 0.187 |
| Calm / Non-Toxic | 10s | 1,201 | -0.980 | 0.115 |

![LINKUSDT Adverse Selection Markouts](figures/LINKUSDT_adverse_selection_markouts.png)

#### LINKUSDT Predictive Modeling Benchmarks (1s and 5s Horizons)

**Horizon: 1s**

**Regression (`fwd_ret_bps`)**

| Model | $R^2_{\text{train}}$ | $R^2_{\text{OOS}}$ | OOS IC | OOS RMSE (Zero Base) | Top Features |
| --- | ---: | ---: | ---: | ---: | --- |
| LinearRegression | +0.1340 | +0.0928 | +0.3370 | 0.9182 (0.9642) | `obi_l1` (0.49), `microprice_diff_bps` (0.47), `obi_weighted` (0.01) |
| Ridge(alpha=10) | +0.1339 | +0.0991 | +0.3363 | 0.9150 (0.9642) | `obi_weighted` (0.25), `obi_l1` (0.17), `microprice_diff_bps` (0.13) |
| RandomForestRegressor | +0.2493 | +0.0995 | +0.3431 | 0.9149 (0.9642) | `microprice_diff_bps` (0.38), `obi_l1` (0.30), `obi_weighted` (0.09) |
| LGBMRegressor | +0.3366 | +0.0616 | +0.3124 | 0.9339 (0.9642) | `microprice_diff_bps` (0.14), `realized_vol_5s_bps` (0.13), `obi_weighted` (0.12) |

**Directional Classification (`Mid Up`)**

| Model | $\text{AUC}_{\text{train}}$ | $\text{AUC}_{\text{OOS}}$ | Balanced Acc | OOS LogLoss (Dummy) | Top Features |
| --- | ---: | ---: | ---: | ---: | --- |
| LogisticRegression | 0.7534 | 0.7021 | 0.5303 | 0.3202 (0.3389) | `obi_weighted` (0.15), `ofi_l5_1s_norm` (0.14), `microprice_diff_bps` (0.13) |
| RandomForestClassifier | 0.8373 | 0.7261 | 0.5240 | 0.3103 (0.3389) | `obi_l1` (0.24), `microprice_diff_bps` (0.22), `obi_weighted` (0.15) |
| LGBMClassifier | 0.9044 | 0.7146 | 0.5197 | 0.3156 (0.3389) | `realized_vol_5s_bps` (0.15), `obi_weighted` (0.14), `microprice_diff_bps` (0.13) |

**Horizon: 5s**

**Regression (`fwd_ret_bps`)**

| Model | $R^2_{\text{train}}$ | $R^2_{\text{OOS}}$ | OOS IC | OOS RMSE (Zero Base) | Top Features |
| --- | ---: | ---: | ---: | ---: | --- |
| LinearRegression | +0.0957 | +0.1216 | +0.3566 | 2.2961 (2.4506) | `obi_l1` (0.45), `microprice_diff_bps` (0.44), `obi_weighted` (0.04) |
| Ridge(alpha=10) | +0.0957 | +0.1206 | +0.3563 | 2.2973 (2.4506) | `obi_weighted` (0.29), `obi_l5` (0.20), `ofi_l5_1s_norm` (0.15) |
| RandomForestRegressor | +0.2975 | +0.0752 | +0.2865 | 2.3559 (2.4506) | `microprice_diff_bps` (0.32), `obi_l1` (0.24), `spread_bps` (0.13) |
| LGBMRegressor | +0.3976 | +0.0152 | +0.2422 | 2.4311 (2.4506) | `spread_bps` (0.20), `realized_vol_5s_bps` (0.19), `microprice_diff_bps` (0.16) |

**Directional Classification (`Mid Up`)**

| Model | $\text{AUC}_{\text{train}}$ | $\text{AUC}_{\text{OOS}}$ | Balanced Acc | OOS LogLoss (Dummy) | Top Features |
| --- | ---: | ---: | ---: | ---: | --- |
| LogisticRegression | 0.6726 | 0.6405 | 0.5832 | 0.5886 (0.6169) | `obi_weighted` (0.20), `ofi_l5_1s_norm` (0.17), `spread_bps` (0.14) |
| RandomForestClassifier | 0.8080 | 0.6182 | 0.5574 | 0.5989 (0.6169) | `microprice_diff_bps` (0.24), `obi_l1` (0.19), `obi_weighted` (0.17) |
| LGBMClassifier | 0.8966 | 0.5598 | 0.5453 | 0.6356 (0.6169) | `spread_bps` (0.21), `realized_vol_5s_bps` (0.17), `microprice_diff_bps` (0.16) |

![LINKUSDT Model Comparison](figures/LINKUSDT_model_comparison.png)

---

## 4. Failed Experiments, Refuted Priors & Limitations

1. **Uncalibrated Microprice Loses at Short Horizons on Wide-Spread Books (Q2):** On `LINKUSDT` (`1.29 bps` mean spread), raw `Microprice` had `-53.84%` RMSE vs `Mid` (`DM = -47.91`) at `100ms`, even though `microprice_diff_bps` positively predicted returns (`HAC t = +18.68`). When discrete mid-prices stay pinned across most `100ms` steps, uncalibrated microprice injects within-spread variance.
2. **Multi-Level OFI (`L5`) Underperformed Top-of-Book OFI (`L1`):** `BTCUSDT` (`OFI L1 t=+17.91` vs `OFI L5 t=+16.60` at `100ms`), `LINKUSDT` (`OFI L1 t=+11.42` vs `OFI L5 t=+7.01` at `100ms`). Deeper book ranks (levels 2–5) introduce resting-quote churn noise rather than immediate price-discovery signal.
3. **Tree Complexity Overfits Microstructure Noise:** `BTCUSDT` 1s (`LGBM train=+0.2627 -> OOS=+0.0005` vs `Ridge +0.1086 -> +0.1028`); `LINKUSDT` 1s (`LGBM train=+0.3366 -> OOS=+0.0616` vs `Ridge +0.1339 -> +0.0991`). Similarly, because `microprice - mid = 0.5 * spread * obi_l1`, including collinear state features caused unregularized `LinearRegression` to destabilize on small-sample runs before `Ridge` regularization.
4. **Static OBI Did Not Collapse in Our Top Volatility Tercile (Q4):** Contrary to our prior that spoofing/flickering weakens static OBI during volatile periods, `obi_l1` retained strong positive HAC $t$-stats across all three volatility terciles in this sample. Capturing major macro announcements or liquidation cascades is required to stress-test spoofing regimes.
5. **Sample Horizon, Fee Drag & L2 Aggregation Limits:** Jump event studies (Q5) had modest sample counts (`BTCUSDT` `n=17`, `LINKUSDT` `n=4`). Moreover, Binance L2 feeds aggregate orders per price level (masking individual cancellations vs. fills and hidden/iceberg liquidity), and reported markouts exclude exchange maker/taker fees.
