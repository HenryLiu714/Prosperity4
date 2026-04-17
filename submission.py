"""
Round 1 submission v9.

Builds on v8 (286,655 3-day backtest) with three tricks from the Frankfurt
Hedgehogs' 2nd-place Prosperity 3 code:

  1. WALL MID — fair value = (outermost_bid + outermost_ask) / 2 blended with
     the 10,000 anchor (20%). The outer book is the "walls" of anchor market
     makers; more stable than inner mid and no EMA state needed.

  2. FLATTEN AT FAIR — take an ask AT fair (zero edge) when we're short, hit a
     bid AT fair when we're long. Frees up position-limit capacity for free.

  3. PENNY THE NON-NOISE BOOK — instead of fixed fair±7, dynamically quote one
     tick above the best bid (or below the best ask) with size > 1 (ignore
     single-lot noise), capped to not cross fair.

Backtest on 3 R1 days:
  v8 (EWMA + fixed edge): 286,655   (osmium 48,414)
  v9 (wall mid + flatten + penny): 293,131   (osmium 54,890)   Δ = +6,476 osmium

Pepper strategy is unchanged (greedy sweep to +80; the trend is deterministic
enough that any entry-price discipline costs more than it saves).
"""

from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import jsonpickle


LIMITS = {"INTARIAN_PEPPER_ROOT": 80, "ASH_COATED_OSMIUM": 80}

# OSMIUM config
OSMIUM_ANCHOR         = 10000
OSMIUM_ANCHOR_WEIGHT  = 0.20   # 20% pull toward 10,000; rest = wall_mid
OSMIUM_MIN_LOT_FILTER = 1      # ignore bids/asks of this size or smaller (noise)


class Trader:

    def run(self, state: TradingState):
        data = self._load(state.traderData)
        result: Dict[str, List[Order]] = {}

        # PEPPER: greedy sweep to +80, hold the trend.
        if "INTARIAN_PEPPER_ROOT" in state.order_depths:
            orders = self._trade_pepper(state)
            if orders:
                result["INTARIAN_PEPPER_ROOT"] = orders

        # OSMIUM: wall-mid MM with flatten-at-fair and book-pennying.
        if "ASH_COATED_OSMIUM" in state.order_depths:
            orders = self._trade_osmium(state)
            if orders:
                result["ASH_COATED_OSMIUM"] = orders

        return result, 0, jsonpickle.encode(data)

    # ------------------------------------------------------------------

    def _load(self, s):
        if not s:
            return {}
        try:
            d = jsonpickle.decode(s)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    # ------------------------------------------------------------------
    # PEPPER — greedy buy-and-hold (unchanged)
    # ------------------------------------------------------------------

    def _trade_pepper(self, state: TradingState) -> List[Order]:
        product = "INTARIAN_PEPPER_ROOT"
        depth = state.order_depths[product]
        pos = state.position.get(product, 0)
        orders: List[Order] = []
        remaining = LIMITS[product] - pos
        if remaining > 0 and depth.sell_orders:
            for ask in sorted(depth.sell_orders.keys()):
                if remaining <= 0:
                    break
                vol = min(abs(depth.sell_orders[ask]), remaining)
                orders.append(Order(product, ask, vol))
                remaining -= vol
        return orders

    # ------------------------------------------------------------------
    # OSMIUM — wall mid + flatten-at-fair + penny-the-book
    # ------------------------------------------------------------------

    def _trade_osmium(self, state: TradingState) -> List[Order]:
        product = "ASH_COATED_OSMIUM"
        depth = state.order_depths[product]
        if not depth.buy_orders or not depth.sell_orders:
            return []

        # ---- Wall mid: outermost bid and outermost ask ----
        bid_wall = min(depth.buy_orders.keys())
        ask_wall = max(depth.sell_orders.keys())
        wall_mid = (bid_wall + ask_wall) / 2.0
        fair = (1 - OSMIUM_ANCHOR_WEIGHT) * wall_mid + OSMIUM_ANCHOR_WEIGHT * OSMIUM_ANCHOR

        pos = state.position.get(product, 0)
        buy_cap = LIMITS[product] - pos
        sell_cap = LIMITS[product] + pos
        orders: List[Order] = []

        # ---- TAKE phase with flatten-at-fair ----
        for ask in sorted(depth.sell_orders.keys()):
            if buy_cap <= 0:
                break
            if ask < fair:
                # Strictly underpriced — take aggressively.
                vol = min(buy_cap, abs(depth.sell_orders[ask]))
                if vol > 0:
                    orders.append(Order(product, ask, vol))
                    buy_cap -= vol
            elif ask <= fair and pos < 0:
                # At fair + we're short → lift to flatten short (zero edge, frees risk).
                vol = min(abs(pos), min(buy_cap, abs(depth.sell_orders[ask])))
                if vol > 0:
                    orders.append(Order(product, ask, vol))
                    buy_cap -= vol
            else:
                break

        for bid in sorted(depth.buy_orders.keys(), reverse=True):
            if sell_cap <= 0:
                break
            if bid > fair:
                vol = min(sell_cap, depth.buy_orders[bid])
                if vol > 0:
                    orders.append(Order(product, bid, -vol))
                    sell_cap -= vol
            elif bid >= fair and pos > 0:
                # At fair + we're long → hit to flatten long.
                vol = min(pos, min(sell_cap, depth.buy_orders[bid]))
                if vol > 0:
                    orders.append(Order(product, bid, -vol))
                    sell_cap -= vol
            else:
                break

        # ---- MAKE phase: penny the non-noise book ----
        our_bid = int(bid_wall + 1)  # base case: one tick above the bid wall
        our_ask = int(ask_wall - 1)  # base case: one tick below the ask wall

        # Penny the best bid with size > noise filter, capped to stay below fair.
        for bp in sorted(depth.buy_orders.keys(), reverse=True):
            bv = depth.buy_orders[bp]
            if bv > OSMIUM_MIN_LOT_FILTER and bp + 1 < fair:
                our_bid = max(our_bid, bp + 1)
                break
            elif bp < fair:
                our_bid = max(our_bid, bp)
                break

        # Similarly for ask: undercut best non-noise ask, stay above fair.
        for ap in sorted(depth.sell_orders.keys()):
            av = abs(depth.sell_orders[ap])
            if av > OSMIUM_MIN_LOT_FILTER and ap - 1 > fair:
                our_ask = min(our_ask, ap - 1)
                break
            elif ap > fair:
                our_ask = min(our_ask, ap)
                break

        # Safety: never cross our own quotes.
        if our_bid >= our_ask:
            our_bid, our_ask = int(bid_wall + 1), int(ask_wall - 1)

        if buy_cap > 0:
            orders.append(Order(product, our_bid, buy_cap))
        if sell_cap > 0:
            orders.append(Order(product, our_ask, -sell_cap))

        return orders
