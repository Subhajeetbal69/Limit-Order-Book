"""Pure mathematical definitions for L2 market microstructure indicators."""

import math
from dataclasses import dataclass

from lob_research.book.events import PriceLevel, TradeEvent
from lob_research.book.order_book import L2State


@dataclass(frozen=True, slots=True)
class BookSnapshotMetrics:
    """Static order-book state indicators derived from a single L2State."""

    best_bid: float
    best_ask: float
    bid_qty_l1: float
    ask_qty_l1: float
    mid_price: float
    spread: float
    spread_bps: float
    microprice: float
    microprice_diff_bps: float
    obi_l1: float
    obi_l3: float
    obi_l5: float
    obi_l10: float
    obi_weighted: float
    bid_depth_l5: float
    ask_depth_l5: float
    bid_depth_l10: float
    ask_depth_l10: float


@dataclass(frozen=True, slots=True)
class OFIContribution:
    """Cont-Kukanov-Stoikov Order Flow Imbalance decomposed into bid and ask sides."""

    bid_ofi_l1: float
    ask_ofi_l1: float
    ofi_l1: float
    bid_ofi_l5: float
    ask_ofi_l5: float
    ofi_l5: float


def compute_obi(bids: tuple[PriceLevel, ...], asks: tuple[PriceLevel, ...], levels: int) -> float:
    """Compute Order Book Imbalance OBI = (Qb - Qa) / (Qb + Qa) over top-K levels."""
    q_bid = sum(float(lvl.qty) for lvl in bids[:levels])
    q_ask = sum(float(lvl.qty) for lvl in asks[:levels])
    denom = q_bid + q_ask
    if denom <= 0.0:
        return 0.0
    return (q_bid - q_ask) / denom


def compute_weighted_obi(
    bids: tuple[PriceLevel, ...],
    asks: tuple[PriceLevel, ...],
    *,
    levels: int = 10,
    decay: float = 0.5,
) -> float:
    """Compute exponentially level-decayed Order Book Imbalance across top-K levels."""
    q_bid = 0.0
    q_ask = 0.0
    for idx, lvl in enumerate(bids[:levels]):
        q_bid += math.exp(-decay * idx) * float(lvl.qty)
    for idx, lvl in enumerate(asks[:levels]):
        q_ask += math.exp(-decay * idx) * float(lvl.qty)
    denom = q_bid + q_ask
    if denom <= 0.0:
        return 0.0
    return (q_bid - q_ask) / denom


def compute_microprice(best_bid: float, bid_qty: float, best_ask: float, ask_qty: float) -> float:
    """Compute volume-weighted microprice: (Ask * Qb + Bid * Qa) / (Qb + Qa)."""
    denom = bid_qty + ask_qty
    if denom <= 0.0:
        return 0.5 * (best_bid + best_ask)
    return (best_ask * bid_qty + best_bid * ask_qty) / denom


def compute_snapshot_metrics(state: L2State) -> BookSnapshotMetrics:
    """Compute spread, OBI variants, depth profile, and microprice from an L2State."""
    if not state.bids or not state.asks:
        raise ValueError(f"Cannot compute metrics on one-sided book for {state.symbol}")

    best_bid = float(state.bids[0].price)
    bid_qty_l1 = float(state.bids[0].qty)
    best_ask = float(state.asks[0].price)
    ask_qty_l1 = float(state.asks[0].qty)

    mid = 0.5 * (best_bid + best_ask)
    spread = best_ask - best_bid
    spread_bps = (spread / mid) * 10_000.0 if mid > 0.0 else 0.0

    microprice = compute_microprice(best_bid, bid_qty_l1, best_ask, ask_qty_l1)
    microprice_diff_bps = ((microprice - mid) / mid) * 10_000.0 if mid > 0.0 else 0.0

    bid_depth_l5 = sum(float(lvl.qty) for lvl in state.bids[:5])
    ask_depth_l5 = sum(float(lvl.qty) for lvl in state.asks[:5])
    bid_depth_l10 = sum(float(lvl.qty) for lvl in state.bids[:10])
    ask_depth_l10 = sum(float(lvl.qty) for lvl in state.asks[:10])

    return BookSnapshotMetrics(
        best_bid=best_bid,
        best_ask=best_ask,
        bid_qty_l1=bid_qty_l1,
        ask_qty_l1=ask_qty_l1,
        mid_price=mid,
        spread=spread,
        spread_bps=spread_bps,
        microprice=microprice,
        microprice_diff_bps=microprice_diff_bps,
        obi_l1=compute_obi(state.bids, state.asks, 1),
        obi_l3=compute_obi(state.bids, state.asks, 3),
        obi_l5=compute_obi(state.bids, state.asks, 5),
        obi_l10=compute_obi(state.bids, state.asks, 10),
        obi_weighted=compute_weighted_obi(state.bids, state.asks, levels=10, decay=0.5),
        bid_depth_l5=bid_depth_l5,
        ask_depth_l5=ask_depth_l5,
        bid_depth_l10=bid_depth_l10,
        ask_depth_l10=ask_depth_l10,
    )


def _level_flow(prev: PriceLevel | None, curr: PriceLevel | None, *, is_bid: bool) -> float:
    """Cont-Kukanov-Stoikov order flow contribution at one book rank.

    For bids, improvement is curr.price > prev.price; for asks, curr.price < prev.price.
    Positive flow indicates added supply/demand at or inside the previous quote;
    negative flow indicates depletion or retreat away from the spread.
    """
    if prev is None and curr is None:
        return 0.0
    if prev is None:
        assert curr is not None
        return float(curr.qty)
    if curr is None:
        return -float(prev.qty)

    improved = curr.price > prev.price if is_bid else curr.price < prev.price
    if improved:
        return float(curr.qty)
    if curr.price == prev.price:
        return float(curr.qty - prev.qty)
    return -float(prev.qty)


def compute_ofi(prev: L2State, curr: L2State, *, max_levels: int = 5) -> OFIContribution:
    """Compute Level-1 and Multi-Level Cont-Kukanov-Stoikov Order Flow Imbalance.

    OFI_n = e^b_n - e^a_n, summed across rank levels 1..K for MLOFI.
    """
    bid_flows: list[float] = []
    ask_flows: list[float] = []

    for idx in range(max_levels):
        prev_bid = prev.bids[idx] if idx < len(prev.bids) else None
        curr_bid = curr.bids[idx] if idx < len(curr.bids) else None
        prev_ask = prev.asks[idx] if idx < len(prev.asks) else None
        curr_ask = curr.asks[idx] if idx < len(curr.asks) else None

        bid_flows.append(_level_flow(prev_bid, curr_bid, is_bid=True))
        ask_flows.append(_level_flow(prev_ask, curr_ask, is_bid=False))

    bid_ofi_l1 = bid_flows[0] if bid_flows else 0.0
    ask_ofi_l1 = ask_flows[0] if ask_flows else 0.0
    bid_ofi_l5 = sum(bid_flows)
    ask_ofi_l5 = sum(ask_flows)

    return OFIContribution(
        bid_ofi_l1=bid_ofi_l1,
        ask_ofi_l1=ask_ofi_l1,
        ofi_l1=bid_ofi_l1 - ask_ofi_l1,
        bid_ofi_l5=bid_ofi_l5,
        ask_ofi_l5=ask_ofi_l5,
        ofi_l5=bid_ofi_l5 - ask_ofi_l5,
    )


def compute_effective_spread_bps(trade: TradeEvent, book_state: L2State) -> float:
    """Compute effective spread in bps: 2 * d_t * (P_trade - Mid) / Mid * 10^4."""
    if not book_state.bids or not book_state.asks:
        return 0.0
    mid = 0.5 * (float(book_state.bids[0].price) + float(book_state.asks[0].price))
    if mid <= 0.0:
        return 0.0
    direction = -1.0 if trade.is_buyer_maker else 1.0
    return (2.0 * direction * (float(trade.price) - mid) / mid) * 10_000.0
