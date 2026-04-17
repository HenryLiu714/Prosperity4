"""
Round 1 submission v8.

Combines:
  - PEPPER: team's greedy buy-and-hold (proven best on 3-day R1 backtest)
  - OSMIUM: EWMA-tracked fair value MM (our improvement; +91% vs team)

Why greedy pepper is correct: pepper is a near-deterministic trend (+0.001/ts,
R²≈0.9999). The dominant edge is "be long 80 shares"; any entry-price premium
you pay up front is dwarfed by the trend gain. Every tick under-positioned is
lost PnL.

Why EWMA osmium: 3-day R1 analysis (30k samples) shows:
  - r(mid, lag 1) = +0.65 to +0.79 (high level persistence)
  - r(mid, lag 100) = +0.46 to +0.65 (slow decay)
  - Consistent with "slow-moving fair value + iid noise" model
  - Best single-tick forecast is current mid (not 10000)
  - But daily mean is always within ~2 of 10000, so a mild anchor helps
"""

from datamodel import OrderDepth, TradingState, Order
from typing import Dict, List
import jsonpickle


LIMITS = {"INTARIAN_PEPPER_ROOT": 80, "ASH_COATED_OSMIUM": 80}

# PEPPER — greedy like team's, no disciplined entry
# (The trend is deterministic enough that premium-paying matters less than speed-of-fill.)

# OSMIUM (v8 tuned on R1 train=[-2,-1], verified on test=[0]):
#   train osm = 31,412    test osm = 17,002    3-day total = 286,655
# vs team's 241251 (3-day total = 256,319) => +30,336 (+11.8%).
OSMIUM_ANCHOR        = 10000
OSMIUM_EWMA_ALPHA    = 0.05   # ~20-tick half-life; tracks the slow μ
OSMIUM_ANCHOR_WEIGHT = 0.2    # 20% toward 10000 (daily μ stays within ±2)
OSMIUM_MAKE_EDGE     = 7      # passive quotes at fair ± 7 (wider = more edge per fill)
OSMIUM_TAKE_EDGE     = 0      # lift any ask <= fair, hit any bid >= fair (strict undervalue)


def _best_bid(od): return max(od.buy_orders.keys()) if od.buy_orders else None
def _best_ask(od): return min(od.sell_orders.keys()) if od.sell_orders else None
def _mid(od):
    bb, ba = _best_bid(od), _best_ask(od)
    return (bb + ba) / 2.0 if (bb is not None and ba is not None) else None


class Trader:

    def run(self, state: TradingState):
        data = self._load(state.traderData)
        result: Dict[str, List[Order]] = {}

        # PEPPER: greedy sweep, no fair-value discipline
        if "INTARIAN_PEPPER_ROOT" in state.order_depths:
            depth = state.order_depths["INTARIAN_PEPPER_ROOT"]
            pos = state.position.get("INTARIAN_PEPPER_ROOT", 0)
            orders = []
            remaining = LIMITS["INTARIAN_PEPPER_ROOT"] - pos
            if remaining > 0 and depth.sell_orders:
                for ask in sorted(depth.sell_orders.keys()):
                    if remaining <= 0:
                        break
                    vol = min(abs(depth.sell_orders[ask]), remaining)
                    orders.append(Order("INTARIAN_PEPPER_ROOT", ask, vol))
                    remaining -= vol
            if orders:
                result["INTARIAN_PEPPER_ROOT"] = orders

        # OSMIUM: EWMA-tracked fair value + wide MM
        if "ASH_COATED_OSMIUM" in state.order_depths:
            depth = state.order_depths["ASH_COATED_OSMIUM"]
            m = _mid(depth)
            if m is not None:
                prev = data.get("osm_ewma", m)
                ewma = OSMIUM_EWMA_ALPHA * m + (1 - OSMIUM_EWMA_ALPHA) * prev
                data["osm_ewma"] = ewma
                fair = (1 - OSMIUM_ANCHOR_WEIGHT) * ewma + OSMIUM_ANCHOR_WEIGHT * OSMIUM_ANCHOR
                orders = self._osmium(state, fair)
                if orders:
                    result["ASH_COATED_OSMIUM"] = orders

        return result, 0, jsonpickle.encode(data)

    def _load(self, s):
        if not s:
            return {}
        try:
            d = jsonpickle.decode(s)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}

    def _osmium(self, state, fair):
        product = "ASH_COATED_OSMIUM"
        depth = state.order_depths[product]
        if not depth.buy_orders or not depth.sell_orders:
            return []
        limit = LIMITS[product]
        pos = state.position.get(product, 0)
        buy_cap = limit - pos
        sell_cap = limit + pos
        orders = []

        # TAKE
        for ask in sorted(depth.sell_orders.keys()):
            if ask > fair - OSMIUM_TAKE_EDGE or buy_cap <= 0:
                break
            vol = min(buy_cap, abs(depth.sell_orders[ask]))
            if vol > 0:
                orders.append(Order(product, ask, vol))
                buy_cap -= vol
        for bid in sorted(depth.buy_orders.keys(), reverse=True):
            if bid < fair + OSMIUM_TAKE_EDGE or sell_cap <= 0:
                break
            vol = min(sell_cap, depth.buy_orders[bid])
            if vol > 0:
                orders.append(Order(product, bid, -vol))
                sell_cap -= vol

        # MAKE
        our_bid = int(round(fair - OSMIUM_MAKE_EDGE))
        our_ask = int(round(fair + OSMIUM_MAKE_EDGE))
        bb, ba = _best_bid(depth), _best_ask(depth)
        our_bid = min(our_bid, ba - 1)
        our_ask = max(our_ask, bb + 1)
        if our_bid >= our_ask:
            our_bid, our_ask = bb, ba

        if buy_cap > 0:
            orders.append(Order(product, int(our_bid), buy_cap))
        if sell_cap > 0:
            orders.append(Order(product, int(our_ask), -sell_cap))

        return orders
