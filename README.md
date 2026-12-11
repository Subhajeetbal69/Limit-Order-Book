# Limit Order Book Reconstruction & Market Microstructure Research

An empirical research system that collects live Binance market data, reconstructs synchronized L2 limit order books deterministically, computes microstructure indicators (Spread, OBI, Microprice, OFI), and investigates short-term price formation.

## Setup with `uv`

```bash
# Install project + dev + research dependencies (uses Python 3.12 from .python-version)
uv sync --all-groups

# Run tests
uv run pytest
```

## Architecture

1. **Ingestion (`src/lob_research/ingestion`)**: Records raw Binance Spot WebSocket (`depth@100ms`, `trade`) and REST `/api/v3/depth` snapshots to disk without transformation.
2. **Order Book (`src/lob_research/book`)**: Deterministic L2 state machine with Binance sequence-ID validation, gap detection, and tape replay.
3. **Features (`src/lob_research/features`)**: Spread, multi-level OBI, Microprice, and Cont-Kukanov-Stoikov Order Flow Imbalance (OFI).
4. **Research (`src/lob_research/research`)**: Multi-horizon hypothesis testing, HAC statistical inference, out-of-sample splits, and interpretable models.
