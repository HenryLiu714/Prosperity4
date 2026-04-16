from __future__ import annotations
from dataclasses import dataclass
import pandas as pd


@dataclass
class Order:
    """
    A single order to be executed by the backtester.

    quantity > 0 → BUY
    quantity < 0 → SELL

    price (optional):
      If set, this is treated as a limit order and fills at exactly this price.
      Use this for market-making strategies where you know your limit price.
      If None, fills as a market order: buys at ask_price_1, sells at bid_price_1.
    """
    product: str
    quantity: int
    price: float | None = None


class Strategy:
    """
    Abstract base class for backtestable strategies.

    Subclass this and implement on_tick(). The backtester calls on_tick() once
    per timestamp, in chronological order, passing only data that is available
    at that moment (no lookahead).

    Example
    -------
    class MeanReversionStrategy(Strategy):
        def __init__(self, window: int = 50):
            self.window = window
            self._mid_history: dict[str, list[float]] = {}

        def on_tick(self, timestamp, price_obs, market_trades, positions):
            orders = []
            for product, price_row in price_obs.items():
                hist = self._mid_history.setdefault(product, [])
                mid = price_row.get("mid_price")
                if pd.isna(mid):
                    continue
                hist.append(mid)
                if len(hist) < self.window:
                    continue  # not enough history yet

                ma = sum(hist[-self.window:]) / self.window
                pos = positions.get(product, 0)

                if mid < ma - 5 and pos < 10:
                    orders.append(Order(product, 2))   # buy
                elif mid > ma + 5 and pos > -10:
                    orders.append(Order(product, -2))  # sell

            return orders

    prices = pd.read_csv('Data/TUTORIAL_ROUND_1/prices_round_0_day_-1.csv', sep=';')
    trades = pd.read_csv('Data/TUTORIAL_ROUND_1/trades_round_0_day_-1.csv', sep=';')

    bt = Backtester(prices, trades, strategy=MeanReversionStrategy(window=50))
    results = bt.run()
    """

    def on_tick(
        self,
        timestamp: int,
        price_obs: dict[str, pd.Series],
        market_trades: list[pd.Series],
        positions: dict[str, int],
    ) -> list[Order]:
        """
        Called once per timestamp with current market data. Return a list of
        Orders to execute, or an empty list to do nothing.

        Parameters
        ----------
        timestamp : int
            Current timestamp (strictly increasing across calls).
        price_obs : dict[str, pd.Series]
            Mapping of product → price row at this timestamp.
            Useful fields: bid_price_1, ask_price_1, mid_price,
            bid_volume_1, ask_volume_1 (and levels 2/3 when available).
            Contains ONLY the current tick — no future data.
        market_trades : list[pd.Series]
            All trades from the market tape at this timestamp.
            Useful for observing what prices/quantities are being transacted.
            Each element has fields: timestamp, product, price, quantity.
        positions : dict[str, int]
            Your current position per product BEFORE any orders this tick
            are applied. Read-only — do not mutate.

        Returns
        -------
        list[Order]
            Orders to execute this tick. Buys fill at ask_price_1,
            sells fill at bid_price_1. Orders that would breach
            position_limits are clipped automatically by the backtester.
        """
        raise NotImplementedError

    def reset(self) -> None:
        """
        Called by the backtester at the start of each run() to reset any
        internal state (e.g. price history, indicators). Override if your
        strategy accumulates state between ticks.
        """
        pass
