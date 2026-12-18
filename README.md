# Limit Order Book Reconstruction & Market Microstructure Research

An end-to-end empirical research system that captures live Binance Spot order book updates and trades, reconstructs synchronized Level-2 limit order books deterministically from raw compressed tapes, computes causal market microstructure indicators (**Spread**, **OBI**, **Microprice**, and **Cont–Kukanov–Stoikov OFI**), and evaluates short-term price formation across contrasting liquidity regimes (`BTCUSDT` vs. `LINKUSDT`).

**Primary Deliverable:** [`report/market_microstructure_atlas.md`](report/market_microstructure_atlas.md) — *Market Microstructure Atlas: An Empirical Study of Order Flow, Liquidity and Short-Term Price Formation*

![Cross-Symbol Signal Decay & Model Comparison](report/figures/cross_symbol_comparison.png)

---

## First-Principles System Architecture

Most market datasets collapse exchange activity into OHLCV bars, hiding queue dynamics, spread changes, and order cancellations. This pipeline preserves exact exchange causality in four decoupled stages:

```mermaid
flowchart LR
    A["Binance Spot WS + REST<br/>(depth@100ms, trade, /api/v3/depth)"] --> B["1. Raw Tape Recorder<br/>Zstd JSONL (data/raw/)"]
    B --> C["2. Deterministic Book Replayer<br/>BookSynchronizer + OrderBook"]
    C --> D["3. Causal Feature Engine<br/>100ms Grid + Indicators (Parquet)"]
    D --> E["4. Empirical Research Lab<br/>HAC Stats + OOS Models -> Atlas"]
```

**Why record raw frames before computing indicators?**  
Computing features on-the-fly and discarding wire messages makes experiments irreproducible. By saving every `ws_depth`, `ws_trade`, `rest_snapshot`, and `sync_marker` into hourly `.jsonl.zst` tapes first, any new feature definition or depth level can be replayed deterministically over the exact same market history.

---

## Key Empirical Highlights (`BTCUSDT` vs. `LINKUSDT`, 30-Min Capture)

| Metric / Finding | `BTCUSDT` (Mega-Cap, Tight Spread) | `LINKUSDT` (Mid-Cap, Wide Spread) |
| --- | --- | --- |
| **Data Integrity** | 94,123 records · 75,473 trades (99.90% synced) · **0 gaps** | 10,489 records · 2,018 trades (100.00% synced) · **0 gaps** |
| **Mean Quoted Spread** | `0.0023 bps` (usually 1 tick) | `1.2899 bps` (~558× wider) |
| **OFI L1 Peak Predictability** | Immediate at `100ms` (`HAC t = +17.91`, `OOS IC = +0.1549`) | Slower build, peaking at `5s` (`OOS IC = +0.2407`, `OOS R² = +0.0431`) |
| **Buy OFI ↑ & Ask Liq ↓ Lift** | `+19.35 pp` upward move lift at `1s` (`z = +29.59`) | `+13.50 pp` upward move lift at `10s` (`z = +16.87`) |
| **Microprice vs. Mid-Price** | Beats Mid across all horizons (`DM = +9.31` at `1s`) | Loses at `100ms` (`-53.84%` RMSE, tick pinning), beats at `1s` (`+5.93%`, `DM = +7.64`) |
| **Models (1s Out-of-Sample)** | `Ridge` $R^2=+0.1028$, `RF` $\text{AUC}=0.7202$ vs. `LGBM` $R^2=+0.0005$ | `Ridge` $R^2=+0.0991$, `RF` $\text{AUC}=0.7261$ vs. `LGBM` $R^2=+0.0616$ |

See [`report/market_microstructure_atlas.md`](report/market_microstructure_atlas.md) for full tables, adverse-selection markouts, jump event studies, and documented failed experiments.

---

## Repository & Module Map

### Configuration
* [`config/settings.toml`](config/settings.toml) — Binance Spot endpoints, target symbols (`BTCUSDT`, `LINKUSDT`), `100ms` depth stream cadence, and storage directories.
* [`src/lob_research/config.py`](src/lob_research/config.py) — Typed configuration loader via Python's built-in `tomllib`.

### Layer 1: Raw Ingestion & Storage (`src/lob_research/ingestion/`)
* [`storage.py`](src/lob_research/ingestion/storage.py) — `TapeWriter` and `TapeReader` streaming `RawTapeRecord` JSON envelopes into UTC-hourly Zstd-compressed `.jsonl.zst` partitions (`data/raw/<SYMBOL>/<YYYYMMDD_HH>.jsonl.zst`).
* [`binance.py`](src/lob_research/ingestion/binance.py) — `BinanceCollector`: async WebSocket client subscribing to combined `@depth@100ms` and `@trade` streams while fetching REST `/api/v3/depth` snapshots in non-blocking background tasks so the WS loop never stalls. Handles stale-snapshot retries, gap resyncs, and exponential-backoff reconnects.

### Layer 2: Deterministic L2 Book Engine (`src/lob_research/book/`)
* [`events.py`](src/lob_research/book/events.py) — Immutable `Decimal`-backed event models (`DepthSnapshot`, `DepthUpdate`, `TradeEvent`) and JSON parsers. Decodes Binance's `is_buyer_maker` (`m`) flag into exact aggressor side (`BUY` vs. `SELL`).
* [`order_book.py`](src/lob_research/book/order_book.py) — `OrderBook` and `BookSide` (`dict` + `bisect`-sorted price index). Enforces strict sequence continuity (`U == prev_u + 1`) and structural invariants (`best_bid < best_ask`, non-negative quantities).
* [`synchronizer.py`](src/lob_research/book/synchronizer.py) — `BookSynchronizer` implementing Binance's official sync state machine (`BUFFERING` → `NEED_SNAPSHOT_REFETCH` / `WAIT_BRIDGE` → `SYNCED` → `DESYNCED`).
* [`replay.py`](src/lob_research/book/replay.py) — `TapeReplayer` & `audit_tape` feeding raw `.jsonl.zst` files back through `BookSynchronizer`, emitting `ReplayedBookUpdate`, `ReplayedTrade`, and `ReplayedBoundary` discontinuity markers.

### Layer 3: Microstructure Indicators & Causal Grid (`src/lob_research/features/`)
* [`indicators.py`](src/lob_research/features/indicators.py) — Pure math for quoted/effective spread, multi-level & exponentially decayed `OBI`, quantity-weighted `Microprice`, and Level-1 / Multi-Level Cont–Kukanov–Stoikov `OFI` ($e_n^b - e_n^a$).
* [`pipeline.py`](src/lob_research/features/pipeline.py) — Aggregates replayed events onto a zero-lookahead `100ms` grid (`replay_to_grid_dataframe`) and computes causal rolling features (`add_rolling_features`) partitioned by `segment_id` so windows never cross resync gaps. Exports Parquet files to `data/processed/`.

### Layer 4: Empirical Research, Models & Report (`src/lob_research/research/`)
* [`targets.py`](src/lob_research/research/targets.py) — Segment-safe multi-horizon forward return/direction targets (`100ms`–`60s`) and `purged_time_split` with embargo buffers to prevent overlapping-label leakage.
* [`statistics.py`](src/lob_research/research/statistics.py) — Newey–West `hac_univariate_ols` (correcting overlapping-horizon autocorrelation) and `diebold_mariano_test`.
* [`studies.py`](src/lob_research/research/studies.py) — Empirical tests for Q1–Q7 and the buy-OFI / ask-depletion hypothesis (signal decay, microprice vs. mid-price, volatility regime split, jump event studies, market-order impact, and passive maker adverse-selection markouts).
* [`models.py`](src/lob_research/research/models.py) — Out-of-sample benchmark ladder (`LinearRegression`, `Ridge`, `LogisticRegression`, `RandomForest`, `LightGBM`) with feature attributions.
* [`plots.py`](src/lob_research/research/plots.py), [`runner.py`](src/lob_research/research/runner.py), [`atlas.py`](src/lob_research/research/atlas.py) — Reproducible chart generation, JSON export, and automated compilation of `report/market_microstructure_atlas.md`.

### CLI Entrypoints (`scripts/`) & Verification (`tests/`)
* [`scripts/record_binance.py`](scripts/record_binance.py) — Live stream collector & status monitor.
* [`scripts/replay_tape.py`](scripts/replay_tape.py) — Offline tape replayer & sync-integrity auditor.
* [`scripts/build_features.py`](scripts/build_features.py) — Raw tape → Parquet feature dataset builder.
* [`scripts/run_research.py`](scripts/run_research.py) — Executes Q1–Q7 studies, models, JSON exports, and plots.
* [`scripts/generate_atlas.py`](scripts/generate_atlas.py) — Compiles `report/market_microstructure_atlas.md`.
* [`tests/`](tests/) — 23 unit and integration tests covering event parsing, book invariants, sync edge cases, async collector/resync parity, indicator identities, causal grid isolation, HAC stats, and end-to-end Atlas generation.

---

## Quickstart (with `uv`)

```bash
# 1. Install dependencies (uses Python 3.12 via .python-version)
uv sync --all-groups

# 2. Run linter and full test suite
uv run ruff check src tests scripts
uv run pytest -v

# 3. Record live Binance Spot market data (e.g., 30 minutes = 1800s)
uv run python scripts/record_binance.py --duration 1800

# 4. Replay raw tape from disk and audit sync integrity (0 gaps expected)
uv run python scripts/replay_tape.py

# 5. Build causal 100ms Parquet feature datasets
uv run python scripts/build_features.py

# 6. Run empirical studies, OOS model benchmarks, and compile the Atlas report
uv run python scripts/generate_atlas.py
```
