"""Typed Binance Spot market-data events and raw JSON parsers."""

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class PriceLevel:
    """A single aggregated price level in an L2 limit order book."""

    price: Decimal
    qty: Decimal


@dataclass(frozen=True, slots=True)
class DepthSnapshot:
    """REST /api/v3/depth snapshot payload."""

    symbol: str
    last_update_id: int
    bids: tuple[PriceLevel, ...]
    asks: tuple[PriceLevel, ...]
    received_at_ns: int = 0


@dataclass(frozen=True, slots=True)
class DepthUpdate:
    """WebSocket <symbol>@depth incremental order book diff event."""

    symbol: str
    event_time_ms: int
    first_update_id: int  # Binance field 'U'
    final_update_id: int  # Binance field 'u'
    bids: tuple[PriceLevel, ...]
    asks: tuple[PriceLevel, ...]
    received_at_ns: int = 0


@dataclass(frozen=True, slots=True)
class TradeEvent:
    """WebSocket <symbol>@trade individual market execution."""

    symbol: str
    event_time_ms: int
    trade_time_ms: int
    trade_id: int
    price: Decimal
    qty: Decimal
    is_buyer_maker: bool
    received_at_ns: int = 0

    @property
    def aggressor_side(self) -> Literal["BUY", "SELL"]:
        """Return market-order aggressor side inferred from Binance's 'm' flag.

        In Binance Spot, is_buyer_maker=True ('m': true) means the resting limit
        order was a buy, so the incoming aggressive market order was a SELL.
        """
        return "SELL" if self.is_buyer_maker else "BUY"

    @property
    def signed_qty(self) -> Decimal:
        """Signed trade quantity (+qty for buyer-initiated, -qty for seller-initiated)."""
        return -self.qty if self.is_buyer_maker else self.qty


def unwrap_combined_stream(payload: dict[str, Any]) -> dict[str, Any]:
    """Unwrap Binance combined-stream envelope {'stream': ..., 'data': {...}} if present."""
    if "data" in payload and "stream" in payload:
        return payload["data"]
    return payload


def _parse_levels(raw_levels: list[list[str]]) -> tuple[PriceLevel, ...]:
    return tuple(PriceLevel(price=Decimal(p), qty=Decimal(q)) for p, q in raw_levels)


def parse_depth_snapshot(
    symbol: str,
    payload: dict[str, Any],
    received_at_ns: int = 0,
) -> DepthSnapshot:
    """Parse a Binance Spot REST /api/v3/depth JSON response."""
    return DepthSnapshot(
        symbol=symbol.upper(),
        last_update_id=int(payload["lastUpdateId"]),
        bids=_parse_levels(payload["bids"]),
        asks=_parse_levels(payload["asks"]),
        received_at_ns=received_at_ns,
    )


def parse_depth_update(
    payload: dict[str, Any],
    received_at_ns: int = 0,
) -> DepthUpdate:
    """Parse a Binance Spot WebSocket depthUpdate JSON message."""
    data = unwrap_combined_stream(payload)
    if data.get("e") != "depthUpdate":
        raise ValueError(f"Expected depthUpdate event, got {data.get('e')!r}")

    return DepthUpdate(
        symbol=str(data["s"]).upper(),
        event_time_ms=int(data["E"]),
        first_update_id=int(data["U"]),
        final_update_id=int(data["u"]),
        bids=_parse_levels(data["b"]),
        asks=_parse_levels(data["a"]),
        received_at_ns=received_at_ns,
    )


def parse_trade_event(
    payload: dict[str, Any],
    received_at_ns: int = 0,
) -> TradeEvent:
    """Parse a Binance Spot WebSocket trade JSON message."""
    data = unwrap_combined_stream(payload)
    if data.get("e") != "trade":
        raise ValueError(f"Expected trade event, got {data.get('e')!r}")

    return TradeEvent(
        symbol=str(data["s"]).upper(),
        event_time_ms=int(data["E"]),
        trade_time_ms=int(data["T"]),
        trade_id=int(data["t"]),
        price=Decimal(data["p"]),
        qty=Decimal(data["q"]),
        is_buyer_maker=bool(data["m"]),
        received_at_ns=received_at_ns,
    )
