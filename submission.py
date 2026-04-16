from datamodel import OrderDepth, TradingState, Order
from typing import List


class Trader:
    TOMATOES_LIMIT = 20
    EMERALDS_LIMIT = 20

    TOMATOES_SPREAD = 4
    EMERALDS_SPREAD = 7

    TOMATOES_SIZE = 8
    EMERALDS_SIZE = 12

    def run(self, state: TradingState) -> tuple[dict[str, List[Order]], int, str]:
        result: dict[str, List[Order]] = {}

        if "TOMATOES" in state.order_depths:
            orders = self._quote_fixed_spread(
                state,
                product="TOMATOES",
                spread=self.TOMATOES_SPREAD,
                size=self.TOMATOES_SIZE,
                limit=self.TOMATOES_LIMIT,
            )
            if orders:
                result["TOMATOES"] = orders

        if "EMERALDS" in state.order_depths:
            orders = self._quote_fixed_spread(
                state,
                product="EMERALDS",
                spread=self.EMERALDS_SPREAD,
                size=self.EMERALDS_SIZE,
                limit=self.EMERALDS_LIMIT,
            )
            if orders:
                result["EMERALDS"] = orders

        return result, 0, ""

    def _quote_fixed_spread(
        self,
        state: TradingState,
        product: str,
        spread: int,
        size: int,
        limit: int,
    ) -> List[Order]:
        depth: OrderDepth = state.order_depths[product]
        orders: List[Order] = []

        if not depth.buy_orders or not depth.sell_orders:
            return []

        best_bid = max(depth.buy_orders.keys())
        best_ask = min(depth.sell_orders.keys())
        mid = (best_bid + best_ask) / 2

        position = state.position.get(product, 0)
        buy_capacity = limit - position
        sell_capacity = limit + position

        our_bid = round(mid) - spread
        our_ask = round(mid) + spread

        our_bid = min(our_bid, best_ask - 1)
        our_ask = max(our_ask, best_bid + 1)
        if our_bid >= our_ask:
            our_bid = best_bid
            our_ask = best_ask

        buy_qty = min(size, buy_capacity)
        sell_qty = min(size, sell_capacity)

        if buy_qty > 0:
            orders.append(Order(product, our_bid, buy_qty))
        if sell_qty > 0:
            orders.append(Order(product, our_ask, -sell_qty))

        return orders
