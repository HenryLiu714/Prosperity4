
## Submission format

Algorithms are uploaded as a single Python file containing a `Trader` class. The platform calls `run()` once per tick (1000 ticks during testing, 10000 for the real round).

```python
from datamodel import OrderDepth, TradingState, Order
from typing import List

class Trader:

    def run(self, state: TradingState) -> tuple[dict[str, List[Order]], int, str]:
        result = {}

        # --- your logic here ---
        product = "TOMATOES"
        if product in state.order_depths:
            depth = state.order_depths[product]
            position = state.position.get(product, 0)
            # ...
            result[product] = [Order(product, 5000, 5)]   # buy 5 at 5000
            result[product] += [Order(product, 5010, -3)] # sell 3 at 5010

        conversions = 0        # conversion requests (advanced, usually 0)
        trader_data = ""       # persisted string passed back next tick
        return result, conversions, trader_data
```

### Key datamodel classes

**`Order(symbol, price, quantity)`** — positive quantity = BUY, negative = SELL.
```python
Order("TOMATOES", 5000, 10)   # buy 10 at 5000
Order("TOMATOES", 5010, -10)  # sell 10 at 5010
```

**`OrderDepth`** — current bot order book for one product.
```python
depth.buy_orders   # dict[price → volume]  — volumes POSITIVE  e.g. {4999: 5, 4998: 15}
depth.sell_orders  # dict[price → volume]  — volumes NEGATIVE  e.g. {5013: -5, 5014: -15}
best_bid = max(depth.buy_orders.keys())
best_ask = min(depth.sell_orders.keys())
```
⚠️ `sell_orders` volumes are **negative** — always use `abs()` when reading quantity.

**`TradingState`** fields:
```python
state.timestamp        # int — current tick
state.traderData       # str — value returned from previous tick
state.order_depths     # dict[symbol → OrderDepth]
state.own_trades       # dict[symbol → list[Trade]] — YOUR fills from last tick
state.market_trades    # dict[symbol → list[Trade]] — OTHER participants' trades from last tick
state.position         # dict[product → int] — current position (missing key = 0)
state.observations     # Observation — plainValueObservations, conversionObservations
state.listings         # dict[symbol → Listing]
```

**`Trade`** fields: `symbol`, `price`, `quantity`, `buyer`, `seller`, `timestamp`.
In `own_trades`: buyer or seller will be `"SUBMISSION"` to identify your side.

### Position limits

Enforced strictly by the exchange. If the **total** buy (or sell) quantity you send in a tick would push position beyond ±limit, **all** orders for that side are cancelled (not just the excess).

```python
# Safe pattern: compute remaining capacity before placing orders
position = state.position.get(product, 0)
buy_capacity  = LIMIT - position   # max you can still buy
sell_capacity = LIMIT + position   # max you can still sell (as positive number)
orders.append(Order(product, bid_price, buy_capacity))   # buy up to limit
orders.append(Order(product, ask_price, -sell_capacity)) # sell up to limit
```

### Persistent state via traderData

AWS Lambda is stateless — class variables may not persist between ticks. Use `traderData` (returned from `run()`, delivered back next tick as `state.traderData`) to store state.

```python
import jsonpickle

class Trader:
    def run(self, state):
        # Restore state
        data = jsonpickle.decode(state.traderData) if state.traderData else {"prices": []}
        data["prices"].append(current_price)
        # ... logic ...
        return result, 0, jsonpickle.encode(data)  # max 50,000 chars
```

### Order execution mechanics

- Orders that **cross the book** (buy at price ≥ best_ask, sell at price ≤ best_bid) fill immediately against bot orders at each level, from best to worst price (price improvement included).
- Orders that **don't cross** become resting limit orders; bots may trade against them during the tick. If no bot fills them they are cancelled.
- `state.own_trades` next tick reveals what got filled.

---

## Backtester

`backtester.py` simulates PnL on historical data without lookahead bias. Three modes:

### Trader mode (drop in your submission Trader class — most accurate)

```python
import pandas as pd
from backtester import Backtester
from submission import Trader   # your submission file

prices = pd.read_csv('Data/TUTORIAL_ROUND_1/prices_round_0_day_-1.csv', sep=';')
trades = pd.read_csv('Data/TUTORIAL_ROUND_1/trades_round_0_day_-1.csv', sep=';')

bt = Backtester(prices, trades, trader=Trader())
results_df = bt.run(show_metrics=True, show_plot=True)
```

Simulates the full exchange: aggressive orders fill against the order book (3 levels), passive resting orders fill when a tape trade occurs at your price. Position limits are enforced exactly as the platform does (all orders cancelled if violated).

### Strategy mode (simpler custom interface)

```python
from strategy import Strategy, Order

class MyStrategy(Strategy):
    def reset(self):
        self._hist = {}  # called at start of each run()

    def on_tick(self, timestamp, price_obs, market_trades, positions):
        # price_obs: dict[product → price row Series]
        # market_trades: list of tape rows at this timestamp
        # positions: dict[product → int], read-only
        return [Order("TOMATOES", -2, price=5010)]  # sell 2 at 5010

bt = Backtester(prices, trades, strategy=MyStrategy())
```

`Order(product, quantity, price=None)` — positive = buy, negative = sell. With `price`, fills at that exact price. Without `price`, fills at ask (buy) or bid (sell).

### Replay mode (analyse a past run's trade_df as your trades)

```python
bt = Backtester(prices, trades)   # no trader or strategy
```

### Common API

```python
m = bt.metrics()   # dict: total_pnl, sharpe_ratio, max_drawdown, win_rate, per_product, ...
bt.plot()          # regenerate plot
```

**Output DataFrame columns:** `timestamp`, `product`, `position`, `avg_entry_price`, `realized_pnl`, `unrealized_pnl`, `total_pnl`, `mid_price`, `bid_price_1`, `ask_price_1`, `trade_executed`, `trade_price`, `trade_qty`

---

## Dataframe structure

Of my trade dataframes (.head()):

	timestamp	buyer	seller	symbol	currency	price	quantity
0	3200	NaN	NaN	EMERALDS	XIRECS	9992.0	8
1	3400	NaN	NaN	TOMATOES	XIRECS	5009.0	2
2	5000	NaN	NaN	EMERALDS	XIRECS	9992.0	7
3	7000	NaN	NaN	TOMATOES	XIRECS	5010.0	4
4	9600	NaN	NaN	TOMATOES	XIRECS	4999.0	5


Of my price dataframes (.head())

	day	timestamp	product	bid_price_1	bid_volume_1	bid_price_2	bid_volume_2	bid_price_3	bid_volume_3	ask_price_1	ask_volume_1	ask_price_2	ask_volume_2	ask_price_3	ask_volume_3	mid_price	profit_and_loss
0	-1	0	TOMATOES	4999	5	4998	15	NaN	NaN	5013	5	5014	15	NaN	NaN	5006.0	0.0
1	-1	0	EMERALDS	9992	14	9990	29	NaN	NaN	10008	14	10010	29	NaN	NaN	10000.0	0.0
2	-1	100	EMERALDS	9992	11	9990	22	NaN	NaN	10008	11	10010	22	NaN	NaN	10000.0	0.0
3	-1	100	TOMATOES	5000	8	4998	21	NaN	NaN	5013	8	5014	21	NaN	NaN	5006.5	0.0
4	-1	200	EMERALDS	9992	15	9990	20	NaN	NaN	10008	15	10010	20	NaN	NaN	10000.0	0.0
