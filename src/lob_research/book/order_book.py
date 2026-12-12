"""L2 Limit Order Book state machine with sorted price levels and invariant checks."""

from bisect import bisect_left, insort
from dataclasses import dataclass
from decimal import Decimal

from lob_research.book.events import DepthSnapshot, DepthUpdate, PriceLevel


class OrderBookError(Exception):
    """Base error for order book state violations."""


class SequenceGapError(OrderBookError):
    """Raised when an incremental update breaks sequence ID continuity."""


class BookInvariantError(OrderBookError):
    """Raised when the order book violates structural invariants (e.g., crossed spread)."""


@dataclass(frozen=True, slots=True)
class L2State:
    """Immutable top-K snapshot of the reconstructed order book."""

    symbol: str
    last_update_id: int
    event_time_ms: int | None
    bids: tuple[PriceLevel, ...]
    asks: tuple[PriceLevel, ...]


class BookSide:
    """One side (bids or asks) of an L2 order book.

    Prices are stored ascending in `_prices` so `bisect_left` works identically
    for both sides; `descending=True` reads from the upper end for bids.
    """

    def __init__(self, *, descending: bool) -> None:
        self._descending = descending
        self._levels: dict[Decimal, Decimal] = {}
        self._prices: list[Decimal] = []

    def clear(self) -> None:
        """Remove all price levels."""
        self._levels.clear()
        self._prices.clear()

    def set_level(self, price: Decimal, qty: Decimal) -> None:
        """Insert, overwrite, or delete a price level."""
        if price <= 0:
            raise BookInvariantError(f"Price must be positive, got {price}")
        if qty < 0:
            raise BookInvariantError(f"Quantity cannot be negative, got {qty} at {price}")

        if qty == 0:
            if price in self._levels:
                del self._levels[price]
                idx = bisect_left(self._prices, price)
                self._prices.pop(idx)
            return

        if price not in self._levels:
            insort(self._prices, price)
        self._levels[price] = qty

    def apply_levels(self, levels: tuple[PriceLevel, ...]) -> None:
        """Apply a batch of price-level updates."""
        for level in levels:
            self.set_level(level.price, level.qty)

    def best_level(self) -> PriceLevel | None:
        """Return best price level (highest bid or lowest ask), or None if empty."""
        if not self._prices:
            return None
        price = self._prices[-1] if self._descending else self._prices[0]
        return PriceLevel(price=price, qty=self._levels[price])

    def best_price(self) -> Decimal | None:
        """Return best price on this side, or None if empty."""
        if not self._prices:
            return None
        return self._prices[-1] if self._descending else self._prices[0]

    def top_n(self, n: int) -> tuple[PriceLevel, ...]:
        """Return top-N price levels ordered from best to worst."""
        if n <= 0 or not self._prices:
            return ()
        if self._descending:
            selected = reversed(self._prices[-n:])
        else:
            selected = iter(self._prices[:n])
        return tuple(PriceLevel(price=p, qty=self._levels[p]) for p in selected)

    def level_count(self) -> int:
        """Number of active non-zero price levels."""
        return len(self._levels)

    def qty_at(self, price: Decimal) -> Decimal:
        """Return displayed quantity at a price, or Decimal(0) if absent."""
        return self._levels.get(price, Decimal(0))

    def total_qty(self, top_n: int | None = None) -> Decimal:
        """Sum displayed quantity across all levels or top-N levels."""
        levels = self.top_n(top_n) if top_n is not None else (
            PriceLevel(p, self._levels[p]) for p in self._prices
        )
        return sum((lvl.qty for lvl in levels), Decimal(0))


class OrderBook:
    """Synchronized L2 limit order book for a single trading pair."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol.upper()
        self.bids = BookSide(descending=True)
        self.asks = BookSide(descending=False)
        self.last_update_id: int | None = None
        self.last_event_time_ms: int | None = None

    def clear(self) -> None:
        """Reset book state prior to a fresh snapshot resync."""
        self.bids.clear()
        self.asks.clear()
        self.last_update_id = None
        self.last_event_time_ms = None

    def apply_snapshot(self, snapshot: DepthSnapshot) -> None:
        """Replace entire book state with an exchange REST depth snapshot."""
        self._assert_symbol(snapshot.symbol)
        self.clear()
        self.bids.apply_levels(snapshot.bids)
        self.asks.apply_levels(snapshot.asks)
        self.last_update_id = snapshot.last_update_id
        self.last_event_time_ms = None
        self.validate_invariants()

    def apply_update(self, update: DepthUpdate, *, is_bridge: bool = False) -> None:
        """Apply an incremental WebSocket depth update after checking sequence continuity."""
        self._assert_symbol(update.symbol)
        if self.last_update_id is None:
            raise OrderBookError("Cannot apply depthUpdate before an initial snapshot")
        if update.final_update_id < update.first_update_id:
            raise SequenceGapError(
                f"Malformed update IDs: u={update.final_update_id} < U={update.first_update_id}"
            )

        expected_next = self.last_update_id + 1
        if is_bridge:
            if not (update.first_update_id <= expected_next <= update.final_update_id):
                raise SequenceGapError(
                    f"Bridge mismatch for {self.symbol}: expected {expected_next} in "
                    f"[{update.first_update_id}, {update.final_update_id}]"
                )
        else:
            if update.first_update_id != expected_next:
                raise SequenceGapError(
                    f"Sequence gap for {self.symbol}: expected U={expected_next}, "
                    f"got U={update.first_update_id} (u={update.final_update_id})"
                )

        self.bids.apply_levels(update.bids)
        self.asks.apply_levels(update.asks)
        self.last_update_id = update.final_update_id
        self.last_event_time_ms = update.event_time_ms
        self.validate_invariants()

    def validate_invariants(self) -> None:
        """Verify structural order book invariants (non-crossed best bid/ask)."""
        best_bid = self.bids.best_price()
        best_ask = self.asks.best_price()
        if best_bid is not None and best_ask is not None and best_bid >= best_ask:
            raise BookInvariantError(
                f"Crossed book for {self.symbol}: best_bid={best_bid} >= best_ask={best_ask}"
            )

    @property
    def best_bid(self) -> PriceLevel | None:
        return self.bids.best_level()

    @property
    def best_ask(self) -> PriceLevel | None:
        return self.asks.best_level()

    @property
    def mid_price(self) -> Decimal | None:
        bid = self.bids.best_price()
        ask = self.asks.best_price()
        if bid is None or ask is None:
            return None
        return (bid + ask) / Decimal(2)

    @property
    def spread(self) -> Decimal | None:
        bid = self.bids.best_price()
        ask = self.asks.best_price()
        if bid is None or ask is None:
            return None
        return ask - bid

    def snapshot_state(self, depth: int = 10) -> L2State:
        """Capture an immutable top-K snapshot of the current book."""
        if self.last_update_id is None:
            raise OrderBookError("OrderBook has not been initialized with a snapshot")
        return L2State(
            symbol=self.symbol,
            last_update_id=self.last_update_id,
            event_time_ms=self.last_event_time_ms,
            bids=self.bids.top_n(depth),
            asks=self.asks.top_n(depth),
        )

    def _assert_symbol(self, symbol: str) -> None:
        if symbol.upper() != self.symbol:
            raise OrderBookError(f"Symbol mismatch: expected {self.symbol}, got {symbol}")
