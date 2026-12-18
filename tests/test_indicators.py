"""Unit tests for Spread, OBI, Microprice, OFI, and effective spread math."""

from decimal import Decimal

import pytest

from lob_research.book import L2State, PriceLevel, TradeEvent
from lob_research.features import (
    compute_effective_spread_bps,
    compute_microprice,
    compute_ofi,
    compute_snapshot_metrics,
)


def _state(
    bids: tuple[tuple[str, str], ...],
    asks: tuple[tuple[str, str], ...],
    *,
    uid: int = 1,
) -> L2State:
    return L2State(
        symbol="BTCUSDT",
        last_update_id=uid,
        event_time_ms=1000,
        bids=tuple(PriceLevel(Decimal(p), Decimal(q)) for p, q in bids),
        asks=tuple(PriceLevel(Decimal(p), Decimal(q)) for p, q in asks),
    )


def test_spread_obi_and_microprice_identity() -> None:
    # Matches prompt example: Qb = 10000, Qa = 2000 => OBI = 2/3 ~= 0.6667
    state = _state(
        bids=(("100.0", "10000"), ("99.5", "1000")),
        asks=(("102.0", "2000"), ("102.5", "4000")),
    )
    m = compute_snapshot_metrics(state)

    assert m.spread == pytest.approx(2.0)
    assert m.mid_price == pytest.approx(101.0)
    assert m.obi_l1 == pytest.approx(8000.0 / 12000.0)
    assert m.obi_l3 == pytest.approx((11000.0 - 6000.0) / 17000.0)

    expected_micro = compute_microprice(100.0, 10000.0, 102.0, 2000.0)
    assert m.microprice == pytest.approx(expected_micro)
    # Microprice sits closer to the thin ask side: (102*10000 + 100*2000) / 12000 = 101.6667
    assert m.microprice > m.mid_price
    # Exact algebraic identity: Microprice - Mid == 0.5 * Spread * OBI_1
    assert (m.microprice - m.mid_price) == pytest.approx(0.5 * m.spread * m.obi_l1)


def test_ofi_covers_all_price_and_quantity_regimes() -> None:
    prev = _state(
        bids=(("100.0", "10"), ("99.0", "20")),
        asks=(("101.0", "12"), ("102.0", "25")),
        uid=1,
    )

    # 1. Bid price moves up (+5), Ask price stays same with size drop (-4)
    #    e^b = +5, e^a = 8 - 12 = -4 => OFI_1 = 5 - (-4) = +9
    curr_up = _state(
        bids=(("100.5", "5"), ("100.0", "10")),
        asks=(("101.0", "8"), ("102.0", "25")),
        uid=2,
    )
    ofi_up = compute_ofi(prev, curr_up, max_levels=2)
    assert ofi_up.bid_ofi_l1 == pytest.approx(5.0)
    assert ofi_up.ask_ofi_l1 == pytest.approx(-4.0)
    assert ofi_up.ofi_l1 == pytest.approx(9.0)

    # 2. Bid price drops (-10), Ask price moves down (+7 aggressive new ask)
    #    e^b = -10, e^a = +7 => OFI_1 = -10 - 7 = -17
    curr_down = _state(
        bids=(("99.0", "20"), ("98.0", "5")),
        asks=(("100.5", "7"), ("101.0", "12")),
        uid=3,
    )
    ofi_down = compute_ofi(prev, curr_down, max_levels=2)
    assert ofi_down.bid_ofi_l1 == pytest.approx(-10.0)
    assert ofi_down.ask_ofi_l1 == pytest.approx(7.0)
    assert ofi_down.ofi_l1 == pytest.approx(-17.0)

    # 3. Bid price stays same (+3 added), Ask price moves up (-12 ask cleared!)
    #    e^b = +3, e^a = -12 => OFI_1 = +15
    curr_ask_lift = _state(
        bids=(("100.0", "13"), ("99.0", "20")),
        asks=(("102.0", "25"), ("103.0", "10")),
        uid=4,
    )
    ofi_lift = compute_ofi(prev, curr_ask_lift, max_levels=2)
    assert ofi_lift.bid_ofi_l1 == pytest.approx(3.0)
    assert ofi_lift.ask_ofi_l1 == pytest.approx(-12.0)
    assert ofi_lift.ofi_l1 == pytest.approx(15.0)


def test_effective_spread_for_buy_and_sell_aggressors() -> None:
    book = _state(bids=(("99.9", "5"),), asks=(("100.1", "5"),))
    # Mid = 100.0, quoted spread = 0.2 -> 20 bps
    buy_trade = TradeEvent(
        symbol="BTCUSDT",
        event_time_ms=1000,
        trade_time_ms=1000,
        trade_id=1,
        price=Decimal("100.1"),
        qty=Decimal("1.0"),
        is_buyer_maker=False,
    )
    sell_trade = TradeEvent(
        symbol="BTCUSDT",
        event_time_ms=1001,
        trade_time_ms=1001,
        trade_id=2,
        price=Decimal("99.9"),
        qty=Decimal("1.0"),
        is_buyer_maker=True,
    )
    assert compute_effective_spread_bps(buy_trade, book) == pytest.approx(20.0)
    assert compute_effective_spread_bps(sell_trade, book) == pytest.approx(20.0)
