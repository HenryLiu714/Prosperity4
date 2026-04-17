from datamodel import OrderDepth, TradingState, Order
from typing import List, Dict
import jsonpickle
import math

# ─────────────────────────────────────────────────────────────────────────────
#  CONSTANTS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

POSITION_LIMITS = {
    "INTARIAN_PEPPER_ROOT": 80,
    "ASH_COATED_OSMIUM":    80,
}

# ── Pepper ────────────────────────────────────────────────────────────────────
# Fair value formula (reverse-engineered, R²=1.0):
#   fv = day_base + timestamp * 0.001
# day_base = 10000 on day -2, increments by +1000 each competition day.
PEPPER_INITIAL_BASE  = 10000
PEPPER_DAY_INCREMENT = 1000
PEPPER_TS_SLOPE      = 0.001

# Quote offset from fair value. Market sits at ±6.5; we quote inside at ±3
# to be best bid/ask and collect the spread on every fill.
PEPPER_QUOTE_OFFSET  = 3

# ── Osmium ────────────────────────────────────────────────────────────────────
# Fair value is a constant ~10,000. Price mean-reverts with lag-1 autocorr ≈ -0.5.
OSMIUM_FAIR_VALUE    = 10000.0

# Market sits at ±8 from fv; we quote inside at ±5 to capture the spread.
OSMIUM_QUOTE_OFFSET  = 4

# Inventory skew: widen the quote on the heavy side to rebalance passively.
OSMIUM_ZSCORE_THRESH  = 1.0   # z-score magnitude that triggers skew
OSMIUM_ROLLING_WINDOW = 500   # ticks (~50 seconds) for rolling std

# Order sizes — match typical market trade size
ORDER_SIZE = 8


# ─────────────────────────────────────────────────────────────────────────────
#  PERSISTENT STATE
# ─────────────────────────────────────────────────────────────────────────────

class TraderState:
    def __init__(self):
        # Pepper: track day_base across day rollovers
        self.pepper_day_base: float = float(PEPPER_INITIAL_BASE)
        self.pepper_last_fv:  float = float(PEPPER_INITIAL_BASE)

        # Osmium: rolling price history for z-score
        self.osm_price_history: List[float] = []
        self.osm_rolling_mean:  float = OSMIUM_FAIR_VALUE
        self.osm_rolling_std:   float = 5.0   # seeded from historical std


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def best_bid(od: OrderDepth):
    if not od.buy_orders:
        return None, None
    p = max(od.buy_orders)
    return p, od.buy_orders[p]

def best_ask(od: OrderDepth):
    if not od.sell_orders:
        return None, None
    p = min(od.sell_orders)
    return p, od.sell_orders[p]

def mid_price(od: OrderDepth):
    bb, _ = best_bid(od)
    ba, _ = best_ask(od)
    if bb is None or ba is None:
        return None
    return (bb + ba) / 2.0

def clamp(desired: int, position: int, limit: int) -> int:
    if desired > 0:
        return min(desired,  limit - position)
    else:
        return max(desired, -limit - position)


# ─────────────────────────────────────────────────────────────────────────────
#  PEPPER  —  biased market maker with long inventory target
#
#  Two edges running simultaneously:
#    1. Trend edge: fv rises ~1 pt/sec. Holding 80 units long = +80 PnL/sec.
#    2. Spread edge: quote inside the market at ±3 and collect ~6 pts per
#       round trip on every fill.
#
#  Long bias: bid is always tight (at fv), ask widens as position grows —
#  so we fill up to 80 quickly and stay there, collecting spread along the way.
# ─────────────────────────────────────────────────────────────────────────────

def run_pepper(
    symbol: str,
    od: OrderDepth,
    position: int,
    timestamp: int,
    ts: TraderState,
) -> List[Order]:

    orders: List[Order] = []
    limit = POSITION_LIMITS[symbol]

    # ── Fair value with day-rollover detection ────────────────────────────────
    mp = mid_price(od)
    if mp is not None:
        if mp - ts.pepper_last_fv > 500:
            n = round((mp - ts.pepper_last_fv) / PEPPER_DAY_INCREMENT)
            ts.pepper_day_base += n * PEPPER_DAY_INCREMENT
    fv = ts.pepper_day_base + timestamp * PEPPER_TS_SLOPE
    ts.pepper_last_fv = fv

    # ── Sweep any asks priced below fair value ────────────────────────────────
    # Free money: someone is selling cheaper than the asset is worth right now.
    remaining = limit - position
    for ask_price in sorted(od.sell_orders.keys()):
        if remaining <= 0:
            break
        if ask_price >= fv:
            break
        vol = min(abs(od.sell_orders[ask_price]), remaining)
        orders.append(Order(symbol, ask_price, vol))
        remaining -= vol
        position  += vol

    # ── Post passive bid at fair value ────────────────────────────────────────
    # Sit at fv so sellers come to us. Better entry than lifting the ask,
    # which eliminates the opening PnL dip.
    bid_qty = clamp(ORDER_SIZE, position, limit)
    if bid_qty > 0:
        orders.append(Order(symbol, math.floor(fv), bid_qty))

    # ── Post passive ask above fair value ─────────────────────────────────────
    # Widen the ask as position grows to discourage sells and stay long.
    # ask_offset = 3 when flat, up to 7 when at position limit.
    long_ratio = position / limit
    ask_offset = PEPPER_QUOTE_OFFSET + int(long_ratio * 4)
    ask_qty = clamp(-ORDER_SIZE, position, limit)
    if ask_qty < 0:
        orders.append(Order(symbol, math.ceil(fv) + ask_offset, ask_qty))

    return orders


# ─────────────────────────────────────────────────────────────────────────────
#  OSMIUM  —  symmetric market maker with z-score inventory skew
#
#  Edge: pure spread capture. fv = 10,000 (constant). Quote inside the market
#  at ±5 to be best bid/ask. When inventory drifts, skew quotes toward the
#  offload side so we rebalance passively without crossing the spread.
# ─────────────────────────────────────────────────────────────────────────────

def run_osmium(
    symbol: str,
    od: OrderDepth,
    position: int,
    ts: TraderState,
) -> List[Order]:

    orders: List[Order] = []
    limit = POSITION_LIMITS[symbol]
    fv    = OSMIUM_FAIR_VALUE

    # ── Update rolling stats ──────────────────────────────────────────────────
    mp = mid_price(od)
    if mp and mp > 0:
        ts.osm_price_history.append(mp)
        if len(ts.osm_price_history) > OSMIUM_ROLLING_WINDOW:
            ts.osm_price_history.pop(0)
        n = len(ts.osm_price_history)
        ts.osm_rolling_mean = sum(ts.osm_price_history) / n
        if n > 1:
            var = sum((x - ts.osm_rolling_mean) ** 2 for x in ts.osm_price_history) / (n - 1)
            ts.osm_rolling_std = max(var ** 0.5, 0.5)

    zscore = (mp - ts.osm_rolling_mean) / ts.osm_rolling_std if mp else 0.0

    # ── Sweep aggressively mispriced orders ───────────────────────────────────
    ba_price, ba_vol = best_ask(od)
    if ba_price is not None and ba_price < fv - 3:
        qty = clamp(-ba_vol, position, limit)
        if qty > 0:
            orders.append(Order(symbol, ba_price, qty))
            position += qty

    bb_price, bb_vol = best_bid(od)
    if bb_price is not None and bb_price > fv + 3:
        qty = clamp(-bb_vol, position, limit)
        if qty < 0:
            orders.append(Order(symbol, bb_price, qty))
            position += qty

    # ── Quote with z-score, inventory, and imbalance skew ───────────────────
    # High zscore (price elevated) → widen bid, tighten ask → offload longs
    # Low zscore  (price depressed) → widen ask, tighten bid → offload shorts
    zscore_skew    = int(math.copysign(2, zscore)) if abs(zscore) > OSMIUM_ZSCORE_THRESH else 0
    inventory_skew = int(position / limit * 2)

    # Imbalance skew: reinforce inventory management when book is one-sided
    _, bb_v = best_bid(od)
    _, ba_v = best_ask(od)
    if bb_v is not None and ba_v is not None and (bb_v + abs(ba_v)) > 0:
        imb = bb_v / (bb_v + abs(ba_v))
        imb_skew = 1 if imb > 0.65 else (-1 if imb < 0.35 else 0)
    else:
        imb_skew = 0

    bid_offset = OSMIUM_QUOTE_OFFSET + max(0,  zscore_skew) + max(0,  inventory_skew) + max(0,  imb_skew)
    ask_offset = OSMIUM_QUOTE_OFFSET + max(0, -zscore_skew) + max(0, -inventory_skew) + max(0, -imb_skew)

    # Scale order size with conviction — bigger when price is far from fair
    size = ORDER_SIZE + (4 if abs(zscore) > 1.5 else 0)
    bid_qty = clamp( size, position, limit)
    ask_qty = clamp(-size, position, limit)

    if bid_qty > 0:
        orders.append(Order(symbol, math.floor(fv) - bid_offset, bid_qty))
    if ask_qty < 0:
        orders.append(Order(symbol, math.ceil(fv)  + ask_offset, ask_qty))

    return orders


# ─────────────────────────────────────────────────────────────────────────────
#  TRADER ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────

class Trader:

    def run(self, state: TradingState):
        try:
            ts: TraderState = jsonpickle.decode(state.traderData) if state.traderData else TraderState()
        except Exception:
            ts = TraderState()

        result: Dict[str, List[Order]] = {}

        for symbol, od in state.order_depths.items():
            position = state.position.get(symbol, 0)

            if symbol == "ASH_COATED_OSMIUM":
                result[symbol] = run_osmium(symbol, od, position, ts)
            elif symbol == "INTARIAN_PEPPER_ROOT":
                result[symbol] = run_pepper(symbol, od, position, state.timestamp, ts)
            else:
                result[symbol] = []

        return result, 0, jsonpickle.encode(ts)
    