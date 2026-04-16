import warnings
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from strategy import Strategy
from datamodel import (
    Order as DOrder, OrderDepth, Trade, TradingState,
    Listing, Observation,
)


class Backtester:
    """
    Backtester for IMC Prosperity competition data.

    Three modes — pass exactly one of `trader` or `strategy`, or neither:

    **Trader mode** — pass a Prosperity `Trader` instance (has a `run(state)`
    method). The backtester constructs a full `TradingState` each tick and
    simulates order execution: aggressive orders fill against the order book,
    passive resting orders fill when a tape trade occurs at your price.
    This is the closest simulation of the actual Prosperity exchange.

    **Strategy mode** — pass a `Strategy` subclass (custom `on_tick` interface).
    Simpler API, fills at bid/ask or a supplied limit price.

    **Replay mode** (neither) — replays `trade_df` as your historical algo trades.

    Multi-day: the 'day' column in price_df disambiguates timestamps when present.

    Parameters
    ----------
    price_df : pd.DataFrame
        Market data: day (optional), timestamp, product, bid_price_1..3,
        bid_volume_1..3, ask_price_1..3, ask_volume_1..3, mid_price.
    trade_df : pd.DataFrame
        Market tape: timestamp, symbol, price, quantity.
    trader : object | None
        Prosperity Trader instance with a run(TradingState) method.
    strategy : Strategy | None
        Strategy subclass instance.
    position_limits : dict[str, int] | None
        Per-product absolute position limits. Enforced strictly in trader mode
        (all orders for that side cancelled, matching exchange behaviour).
    """

    PRICE_REQUIRED = {"timestamp", "product", "bid_price_1", "ask_price_1", "mid_price"}
    TRADE_REQUIRED = {"timestamp", "symbol", "price", "quantity"}

    def __init__(self, price_df: pd.DataFrame, trade_df: pd.DataFrame,
                 trader=None,
                 strategy: Strategy | None = None,
                 position_limits: dict | None = None):
        if trader is not None and strategy is not None:
            raise ValueError("Pass either trader or strategy, not both.")
        self._raw_price_df = price_df.copy()
        self._raw_trade_df = trade_df.copy()
        self.trader = trader
        self.strategy = strategy
        self.position_limits = position_limits or {}
        self._results: pd.DataFrame | None = None
        self._cached_metrics: dict | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, show_metrics: bool = True, show_plot: bool = True) -> pd.DataFrame:
        """
        Run the backtest and return the results DataFrame.

        Returns a DataFrame with one row per (timestamp, product), containing
        position, realized/unrealized/total PnL, and trade details.
        """
        self._results = None
        self._cached_metrics = None

        if self.trader is not None:
            _, price_lookup, tape_index, ordered_ts, products = self._prepare_common()
            self._results = self._run_trader(price_lookup, tape_index, ordered_ts, products)
        elif self.strategy is not None:
            self.strategy.reset()
            _, price_lookup, tape_index, ordered_ts, products = self._prepare_common()
            self._results = self._run_strategy(price_lookup, tape_index, ordered_ts, products)
        else:
            price_df, trade_index = self._prepare_data()
            self._results = self._build_position_pnl_df(price_df, trade_index)

        if show_metrics:
            m = self.metrics()
            self._print_metrics(m)
        if show_plot:
            self.plot()

        return self._results

    def run_monte_carlo(self,
                        num_simulations: int = 100,
                        seed: int = 42,
                        price_noise_scale: float = 0.35,
                        trade_noise_scale: float = 0.35) -> dict:
        """
        Run a Monte Carlo backtest by perturbing historical prices/trades.

        The normal backtest remains available via run(). This method first runs
        a baseline deterministic backtest, then runs N perturbed simulations.

        Returns
        -------
        dict with keys:
          - baseline_metrics: dict
          - simulations: pd.DataFrame (one row per simulation)
          - summary: dict (distribution statistics)
        """
        if num_simulations <= 0:
            raise ValueError("num_simulations must be > 0")
        if price_noise_scale < 0 or trade_noise_scale < 0:
            raise ValueError("noise scales must be >= 0")

        # Baseline deterministic run on original data.
        self.run(show_metrics=False, show_plot=False)
        baseline_metrics = self.metrics()

        rng = np.random.default_rng(seed)
        sim_rows: list[dict] = []

        for sim_id in range(num_simulations):
            mc_price_df, mc_trade_df = self._make_monte_carlo_inputs(
                rng=rng,
                price_noise_scale=price_noise_scale,
                trade_noise_scale=trade_noise_scale,
            )

            trader = self._clone_actor(self.trader) if self.trader is not None else None
            strategy = self._clone_actor(self.strategy) if self.strategy is not None else None

            bt = Backtester(
                mc_price_df,
                mc_trade_df,
                trader=trader,
                strategy=strategy,
                position_limits=self.position_limits.copy(),
            )
            bt.run(show_metrics=False, show_plot=False)
            m = bt.metrics()

            row = {
                "simulation": sim_id + 1,
                "total_pnl": float(m["total_pnl"]),
                "sharpe_ratio": float(m["sharpe_ratio"]) if pd.notna(m["sharpe_ratio"]) else float("nan"),
                "max_drawdown": float(m["max_drawdown"]),
                "win_rate": float(m["win_rate"]) if pd.notna(m["win_rate"]) else float("nan"),
                "total_trades": int(m["total_trades"]),
            }
            for product, pm in m["per_product"].items():
                row[f"{product}_pnl"] = float(pm["total_pnl"])
            sim_rows.append(row)

        sims = pd.DataFrame(sim_rows)
        summary = {
            "num_simulations": int(num_simulations),
            "seed": int(seed),
            "baseline_total_pnl": float(baseline_metrics["total_pnl"]),
            "total_pnl_mean": float(sims["total_pnl"].mean()),
            "total_pnl_std": float(sims["total_pnl"].std(ddof=1)) if len(sims) > 1 else 0.0,
            "total_pnl_p05": float(sims["total_pnl"].quantile(0.05)),
            "total_pnl_p50": float(sims["total_pnl"].quantile(0.50)),
            "total_pnl_p95": float(sims["total_pnl"].quantile(0.95)),
            "prob_total_pnl_positive": float((sims["total_pnl"] > 0).mean()),
            "sharpe_mean": float(sims["sharpe_ratio"].mean(skipna=True)),
            "max_drawdown_mean": float(sims["max_drawdown"].mean()),
        }

        return {
            "baseline_metrics": baseline_metrics,
            "simulations": sims,
            "summary": summary,
        }

    def _clone_actor(self, actor):
        if actor is None:
            return None
        try:
            return copy.deepcopy(actor)
        except Exception:
            warnings.warn("Could not deepcopy trader/strategy; reusing original instance.")
            return actor

    def _make_monte_carlo_inputs(self,
                                 rng: np.random.Generator,
                                 price_noise_scale: float,
                                 trade_noise_scale: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Create perturbed price/trade data for one Monte Carlo simulation."""
        price_df = self._raw_price_df.copy()
        trade_df = self._raw_trade_df.copy()

        # Product-specific noise scale based on one-tick mid-price changes.
        sigma_by_product: dict[str, float] = {}
        for product, sub in price_df.groupby("product"):
            mids = pd.to_numeric(sub["mid_price"], errors="coerce")
            sigma = float(mids.diff().std())
            if not np.isfinite(sigma) or sigma <= 0:
                sigma = 1.0
            sigma_by_product[product] = sigma

        price_cols = [
            "bid_price_1", "bid_price_2", "bid_price_3",
            "ask_price_1", "ask_price_2", "ask_price_3",
            "mid_price",
        ]

        # Add one shared row shift per row to preserve spread structure.
        row_sigma = price_df["product"].map(lambda p: sigma_by_product.get(p, 1.0)).astype(float)
        row_shift = rng.normal(loc=0.0, scale=price_noise_scale * row_sigma.values)

        for col in price_cols:
            if col not in price_df.columns:
                continue
            vals = pd.to_numeric(price_df[col], errors="coerce")
            shifted = vals + row_shift
            shifted = np.where(np.isfinite(vals), np.round(shifted), vals)
            price_df[col] = shifted

        # Ensure each available bid level remains strictly below ask level.
        for lvl in [1, 2, 3]:
            bp_col = f"bid_price_{lvl}"
            ap_col = f"ask_price_{lvl}"
            if bp_col in price_df.columns and ap_col in price_df.columns:
                bp = pd.to_numeric(price_df[bp_col], errors="coerce")
                ap = pd.to_numeric(price_df[ap_col], errors="coerce")
                mask = bp.notna() & ap.notna() & (bp >= ap)
                price_df.loc[mask, bp_col] = (ap[mask] - 1).values

        # Perturb tape trade prices by symbol-level sigma.
        if "symbol" in trade_df.columns and "price" in trade_df.columns:
            trade_sigma = trade_df["symbol"].map(lambda p: sigma_by_product.get(p, 1.0)).astype(float)
            trade_shift = rng.normal(loc=0.0, scale=trade_noise_scale * trade_sigma.values)
            trade_price = pd.to_numeric(trade_df["price"], errors="coerce")
            perturbed = np.where(np.isfinite(trade_price), np.round(trade_price + trade_shift), trade_price)
            trade_df["price"] = np.where(np.isfinite(perturbed), np.maximum(1, perturbed), perturbed)

        return price_df, trade_df

    def metrics(self) -> dict:
        """
        Return a dict of performance metrics. Requires run() to have been called.
        """
        if self._results is None:
            raise RuntimeError("Call run() before metrics().")
        if self._cached_metrics is not None:
            return self._cached_metrics
        self._cached_metrics = self._compute_metrics(self._results)
        return self._cached_metrics

    def plot(self, per_product: bool = True) -> None:
        """
        Plot cumulative total PnL and position over time.
        Requires run() to have been called.
        """
        if self._results is None:
            raise RuntimeError("Call run() before plot().")

        df = self._results
        products = sorted(df["product"].unique())
        m = self.metrics()

        # Aggregate combined PnL per timestamp
        combined = df.groupby("timestamp")["total_pnl"].sum().reset_index()

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

        # --- Top subplot: cumulative total PnL ---
        if per_product:
            for product in products:
                sub = df[df["product"] == product][["timestamp", "total_pnl"]]
                ax1.plot(sub["timestamp"], sub["total_pnl"], label=product, linewidth=1)
        ax1.plot(combined["timestamp"], combined["total_pnl"],
                 label="Combined", color="black", linewidth=2)
        ax1.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax1.set_ylabel("Total PnL")
        ax1.set_title(
            f"Backtester  —  {m['total_trades']} trades  |  "
            f"Total PnL: {m['total_pnl']:.2f}  |  "
            f"Sharpe: {m['sharpe_ratio']:.3f}  |  "
            f"Max DD: {m['max_drawdown']:.2f}"
        )
        ax1.legend(loc="upper left")
        ax1.grid(True, alpha=0.3)

        # --- Bottom subplot: position ---
        for product in products:
            sub = df[df["product"] == product][["timestamp", "position"]]
            ax2.plot(sub["timestamp"], sub["position"], label=product, linewidth=1)
        ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax2.set_ylabel("Position")
        ax2.set_xlabel("Timestamp")
        ax2.legend(loc="upper left")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def _prepare_data(self) -> tuple[pd.DataFrame, dict]:
        price_df = self._raw_price_df.copy()
        trade_df = self._raw_trade_df.copy()

        # Validate columns
        missing_price = self.PRICE_REQUIRED - set(price_df.columns)
        if missing_price:
            raise ValueError(f"price_df missing columns: {missing_price}")
        missing_trade = self.TRADE_REQUIRED - set(trade_df.columns)
        if missing_trade:
            raise ValueError(f"trade_df missing columns: {missing_trade}")

        # Rename symbol → product
        trade_df = trade_df.rename(columns={"symbol": "product"})

        # Sort price data — respect 'day' column if present for multi-day
        sort_keys = (["day", "timestamp", "product"]
                     if "day" in price_df.columns
                     else ["timestamp", "product"])
        price_df = price_df.sort_values(sort_keys).reset_index(drop=True)

        # Sort trades
        trade_sort = (["day", "timestamp", "product"]
                      if "day" in trade_df.columns
                      else ["timestamp", "product"])
        trade_df = trade_df.sort_values([k for k in trade_sort if k in trade_df.columns])

        # Build trade index: (timestamp, product) → list of trade rows
        trade_index: dict[tuple, list] = {}
        for row in trade_df.itertuples(index=False):
            key = (row.timestamp, row.product)
            trade_index.setdefault(key, []).append(row)

        return price_df, trade_index

    def _prepare_common(self):
        """Shared setup for strategy mode: returns sorted price structures and tape index."""
        price_df = self._raw_price_df.copy()
        trade_df = self._raw_trade_df.copy()

        missing_price = self.PRICE_REQUIRED - set(price_df.columns)
        if missing_price:
            raise ValueError(f"price_df missing columns: {missing_price}")
        missing_trade = self.TRADE_REQUIRED - set(trade_df.columns)
        if missing_trade:
            raise ValueError(f"trade_df missing columns: {missing_trade}")

        trade_df = trade_df.rename(columns={"symbol": "product"})

        sort_keys = (["day", "timestamp", "product"]
                     if "day" in price_df.columns
                     else ["timestamp", "product"])
        price_df = price_df.sort_values(sort_keys).reset_index(drop=True)

        products = sorted(price_df["product"].unique())
        price_lookup = price_df.set_index(["timestamp", "product"])

        if "day" in price_df.columns:
            ordered_ts = (price_df[["day", "timestamp"]]
                          .drop_duplicates()
                          .sort_values(["day", "timestamp"])
                          .itertuples(index=False))
            ordered_ts = list(ordered_ts)
        else:
            ordered_ts = sorted(price_df["timestamp"].unique())

        # Tape index: timestamp → list of Series rows (market trades at that tick)
        tape_index: dict[int, list] = {}
        for row in trade_df.itertuples(index=False):
            tape_index.setdefault(row.timestamp, []).append(row)

        return price_df, price_lookup, tape_index, ordered_ts, products

    # ------------------------------------------------------------------
    # Trader-driven simulation loop (Prosperity Trader class interface)
    # ------------------------------------------------------------------

    def _build_order_depth(self, prow) -> OrderDepth:
        """Construct an OrderDepth from a price row (all 3 bid/ask levels)."""
        depth = OrderDepth()
        for lvl in [1, 2, 3]:
            bp = prow.get(f"bid_price_{lvl}") if hasattr(prow, "get") else prow[f"bid_price_{lvl}"]
            bv = prow.get(f"bid_volume_{lvl}") if hasattr(prow, "get") else prow.get(f"bid_volume_{lvl}", float("nan"))
            ap = prow.get(f"ask_price_{lvl}") if hasattr(prow, "get") else prow[f"ask_price_{lvl}"]
            av = prow.get(f"ask_volume_{lvl}") if hasattr(prow, "get") else prow.get(f"ask_volume_{lvl}", float("nan"))
            if pd.notna(bp) and pd.notna(bv):
                depth.buy_orders[int(bp)] = int(bv)
            if pd.notna(ap) and pd.notna(av):
                depth.sell_orders[int(ap)] = -int(av)  # sell_orders use negative volumes
        return depth

    def _fill_orders(self, product: str, orders: list, depth: OrderDepth,
                     tape_rows: list, pos: int) -> list[tuple[float, int]]:
        """
        Simulate order fills for one product in one tick.

        Two fill paths (matching Prosperity exchange behaviour):
          1. Aggressive: order price crosses the book → fill at each book level price.
          2. Passive:    resting portion checked against tape trades at our price.

        Returns list of (fill_price, signed_qty) tuples.
        """
        fills = []

        for order in orders:
            signed_qty = order.quantity   # positive=buy, negative=sell
            order_price = order.price
            remaining = abs(signed_qty)

            if signed_qty > 0:  # BUY
                # Aggressive: fill against sell_orders at ask <= order_price
                for ask_price in sorted(depth.sell_orders.keys()):
                    if ask_price > order_price or remaining == 0:
                        break
                    available = abs(depth.sell_orders[ask_price])
                    fill = min(remaining, available)
                    fills.append((float(ask_price), fill))
                    pos += fill
                    remaining -= fill

                # Passive: check tape for trades at price <= order_price
                if remaining > 0:
                    for t in tape_rows:
                        if remaining == 0:
                            break
                        if t.price <= order_price:
                            fill = min(remaining, t.quantity)
                            fills.append((float(order_price), fill))  # fill at our limit
                            pos += fill
                            remaining -= fill

            else:  # SELL
                # Aggressive: fill against buy_orders at bid >= order_price
                for bid_price in sorted(depth.buy_orders.keys(), reverse=True):
                    if bid_price < order_price or remaining == 0:
                        break
                    available = depth.buy_orders[bid_price]
                    fill = min(remaining, available)
                    fills.append((float(bid_price), -fill))
                    pos -= fill
                    remaining -= fill

                # Passive: check tape for trades at price >= order_price
                if remaining > 0:
                    for t in tape_rows:
                        if remaining == 0:
                            break
                        if t.price >= order_price:
                            fill = min(remaining, t.quantity)
                            fills.append((float(order_price), -fill))  # fill at our limit
                            pos -= fill
                            remaining -= fill

        return fills

    def _enforce_position_limits(self, product: str, orders: list, pos: int) -> list:
        """
        Cancel all buy orders if they would push position over limit, and/or
        all sell orders if they would push position under -limit.
        Matches the Prosperity exchange enforcement rule exactly.
        """
        limit = self.position_limits.get(product)
        if limit is None:
            return orders

        total_buy = sum(o.quantity for o in orders if o.quantity > 0)
        total_sell = sum(abs(o.quantity) for o in orders if o.quantity < 0)

        cancel_buys = (pos + total_buy) > limit
        cancel_sells = (pos - total_sell) < -limit

        if cancel_buys:
            warnings.warn(f"{product}: buy orders cancelled — would exceed limit {limit} (pos={pos}).")
        if cancel_sells:
            warnings.warn(f"{product}: sell orders cancelled — would breach limit -{limit} (pos={pos}).")

        return [o for o in orders
                if not (cancel_buys and o.quantity > 0)
                and not (cancel_sells and o.quantity < 0)]

    def _run_trader(self, price_lookup, tape_index, ordered_ts, products) -> pd.DataFrame:
        """Simulation loop for a Prosperity Trader class."""
        positions: dict[str, int] = {p: 0 for p in products}
        cost_bases: dict[str, float] = {p: 0.0 for p in products}
        realized_pnls: dict[str, float] = {p: 0.0 for p in products}

        trader_data = ""
        own_trades_prev: dict[str, list] = {p: [] for p in products}
        listings = {p: Listing(p, p, "XIRECS") for p in products}
        empty_obs = Observation({}, {})

        rows = []
        for ts_entry in ordered_ts:
            ts = ts_entry.timestamp if hasattr(ts_entry, "_fields") else ts_entry

            # Build order depths and price obs from current tick
            order_depths: dict[str, OrderDepth] = {}
            price_obs: dict[str, object] = {}
            for product in products:
                try:
                    prow = price_lookup.loc[(ts, product)]
                    if isinstance(prow, pd.DataFrame):
                        prow = prow.iloc[0]
                    price_obs[product] = prow
                    order_depths[product] = self._build_order_depth(prow)
                except KeyError:
                    order_depths[product] = OrderDepth()

            # Build market_trades dict from tape (current tick)
            tape_rows = tape_index.get(ts, [])
            market_trades: dict[str, list[Trade]] = {p: [] for p in products}
            for t in tape_rows:
                product = t.product
                if product in market_trades:
                    market_trades[product].append(
                        Trade(product, int(t.price), int(t.quantity), "", "", ts)
                    )

            # Construct TradingState — only current + past data, no lookahead
            state = TradingState(
                traderData=trader_data,
                timestamp=ts,
                listings=listings,
                order_depths=order_depths,
                own_trades=own_trades_prev,
                market_trades=market_trades,
                position={p: positions[p] for p in products if positions[p] != 0},
                observations=empty_obs,
            )

            # Call trader
            try:
                result, _conversions, trader_data = self.trader.run(state)
            except Exception as e:
                warnings.warn(f"Trader.run() raised at ts={ts}: {e}")
                result = {}
                trader_data = ""

            # Simulate order execution per product
            executed: dict[str, list[tuple[float, int]]] = {}
            new_own_trades: dict[str, list] = {p: [] for p in products}

            for product, orders in result.items():
                if not orders or product not in products:
                    continue
                pos = positions[product]
                orders = self._enforce_position_limits(product, orders, pos)
                depth = order_depths.get(product, OrderDepth())
                tape = market_trades.get(product, [])
                fills = self._fill_orders(product, orders, depth, tape, pos)

                for fill_price, fill_signed_qty in fills:
                    self._update_position(product, fill_signed_qty, fill_price,
                                          positions, cost_bases, realized_pnls)
                    buyer = "SUBMISSION" if fill_signed_qty > 0 else ""
                    seller = "SUBMISSION" if fill_signed_qty < 0 else ""
                    new_own_trades[product].append(
                        Trade(product, int(fill_price), abs(int(fill_signed_qty)),
                              buyer, seller, ts)
                    )

                if fills:
                    executed[product] = fills

            own_trades_prev = new_own_trades

            # Emit one output row per product
            for product in products:
                prow = price_obs.get(product)
                bid1 = ask1 = mid = float("nan")
                if prow is not None:
                    bid1 = prow.get("bid_price_1") if hasattr(prow, "get") else prow["bid_price_1"]
                    ask1 = prow.get("ask_price_1") if hasattr(prow, "get") else prow["ask_price_1"]
                    mid  = prow.get("mid_price")   if hasattr(prow, "get") else prow["mid_price"]

                pos = positions[product]
                realized = realized_pnls[product]
                cb = cost_bases[product]

                if pos != 0 and pd.notna(mid):
                    avg_entry = cb / pos
                    unrealized = pos * (mid - avg_entry)
                else:
                    avg_entry = float("nan")
                    unrealized = 0.0

                product_fills = executed.get(product, [])
                trade_executed = bool(product_fills)
                if product_fills:
                    last_price = product_fills[-1][0]
                    last_qty = sum(f[1] for f in product_fills)
                else:
                    last_price = last_qty = float("nan")

                rows.append({
                    "timestamp": ts,
                    "product": product,
                    "position": pos,
                    "avg_entry_price": avg_entry if pos != 0 else float("nan"),
                    "realized_pnl": realized,
                    "unrealized_pnl": unrealized,
                    "total_pnl": realized + unrealized,
                    "mid_price": mid,
                    "bid_price_1": bid1,
                    "ask_price_1": ask1,
                    "trade_executed": trade_executed,
                    "trade_price": last_price,
                    "trade_qty": last_qty,
                })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Strategy-driven simulation loop
    # ------------------------------------------------------------------

    def _run_strategy(self, price_lookup, tape_index, ordered_ts, products) -> pd.DataFrame:
        positions: dict[str, int] = {p: 0 for p in products}
        cost_bases: dict[str, float] = {p: 0.0 for p in products}
        realized_pnls: dict[str, float] = {p: 0.0 for p in products}

        rows = []
        for ts_entry in ordered_ts:
            ts = ts_entry.timestamp if hasattr(ts_entry, "_fields") else ts_entry

            # Build price observations for all products at this tick (no future data)
            price_obs: dict[str, pd.Series] = {}
            for product in products:
                try:
                    prow = price_lookup.loc[(ts, product)]
                    if isinstance(prow, pd.DataFrame):
                        prow = prow.iloc[0]
                    price_obs[product] = prow
                except KeyError:
                    pass

            # Market tape trades visible at this tick
            market_trades = tape_index.get(ts, [])

            # Ask strategy for orders — pass a read-only copy of positions
            orders = self.strategy.on_tick(ts, price_obs, market_trades, dict(positions))

            # Track which products had an execution this tick
            executed: dict[str, tuple[float, int]] = {}  # product → (fill_price, signed_qty)

            for order in (orders or []):
                product = order.product
                signed_qty = order.quantity
                if signed_qty == 0:
                    continue

                prow = price_obs.get(product)
                if prow is None:
                    warnings.warn(f"Order for unknown product '{product}' at {ts} — skipped.")
                    continue

                # Determine fill price:
                #   limit order (order.price set) → fill at that exact price
                #   market order                  → buy at ask_price_1, sell at bid_price_1
                if order.price is not None:
                    fill_price = order.price
                elif signed_qty > 0:
                    fill_price = prow.get("ask_price_1") if hasattr(prow, "get") else prow["ask_price_1"]
                    if pd.isna(fill_price):
                        fill_price = prow.get("mid_price") if hasattr(prow, "get") else prow["mid_price"]
                else:
                    fill_price = prow.get("bid_price_1") if hasattr(prow, "get") else prow["bid_price_1"]
                    if pd.isna(fill_price):
                        fill_price = prow.get("mid_price") if hasattr(prow, "get") else prow["mid_price"]

                if pd.isna(fill_price):
                    warnings.warn(f"No fill price for {product} at {ts} — order skipped.")
                    continue

                # Enforce position limits by clipping
                if product in self.position_limits:
                    limit = self.position_limits[product]
                    new_pos = positions[product] + signed_qty
                    if abs(new_pos) > limit:
                        clipped = int(np.sign(signed_qty) * max(0, limit - abs(positions[product])))
                        if clipped == 0:
                            warnings.warn(
                                f"{product}: position already at limit {limit} at {ts} — order skipped."
                            )
                            continue
                        warnings.warn(
                            f"{product}: order qty {signed_qty} clipped to {clipped} (limit {limit}) at {ts}."
                        )
                        signed_qty = clipped

                self._update_position(product, signed_qty, fill_price,
                                      positions, cost_bases, realized_pnls)
                executed[product] = (fill_price, signed_qty)

            # Emit one row per product
            for product in products:
                prow = price_obs.get(product)
                bid1 = ask1 = mid = float("nan")
                if prow is not None:
                    bid1 = prow.get("bid_price_1") if hasattr(prow, "get") else prow["bid_price_1"]
                    ask1 = prow.get("ask_price_1") if hasattr(prow, "get") else prow["ask_price_1"]
                    mid  = prow.get("mid_price")   if hasattr(prow, "get") else prow["mid_price"]

                pos = positions[product]
                realized = realized_pnls[product]
                cb = cost_bases[product]

                if pos != 0 and pd.notna(mid):
                    avg_entry = cb / pos
                    unrealized = pos * (mid - avg_entry)
                else:
                    avg_entry = float("nan")
                    unrealized = 0.0

                fill = executed.get(product)
                rows.append({
                    "timestamp": ts,
                    "product": product,
                    "position": pos,
                    "avg_entry_price": avg_entry if pos != 0 else float("nan"),
                    "realized_pnl": realized,
                    "unrealized_pnl": unrealized,
                    "total_pnl": realized + unrealized,
                    "mid_price": mid,
                    "bid_price_1": bid1,
                    "ask_price_1": ask1,
                    "trade_executed": fill is not None,
                    "trade_price": fill[0] if fill else float("nan"),
                    "trade_qty": fill[1] if fill else float("nan"),
                })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Direction inference
    # ------------------------------------------------------------------

    def _infer_direction(self, trade_price: float, trade_qty: int,
                         bid1, ask1, mid) -> int:
        """
        Return +quantity (BUY) or -quantity (SELL).
        Compares trade execution price to the bid/ask spread.
        """
        if pd.notna(bid1) and pd.notna(ask1):
            if trade_price <= bid1:
                return trade_qty       # passive buy: someone hit our bid
            elif trade_price >= ask1:
                return -trade_qty      # passive sell: someone lifted our ask
            else:
                # Execution inside spread — use mid as tiebreak
                if pd.notna(mid):
                    return trade_qty if trade_price <= mid else -trade_qty
                return trade_qty       # default BUY
        elif pd.notna(mid):
            warnings.warn(
                f"bid/ask NaN at trade_price={trade_price}; using mid_price for direction."
            )
            return trade_qty if trade_price <= mid else -trade_qty
        else:
            warnings.warn(
                f"bid/ask and mid all NaN at trade_price={trade_price}; defaulting to BUY."
            )
            return trade_qty

    # ------------------------------------------------------------------
    # Core simulation loop (no lookahead)
    # ------------------------------------------------------------------

    def _build_position_pnl_df(self, price_df: pd.DataFrame,
                                trade_index: dict) -> pd.DataFrame:
        products = sorted(price_df["product"].unique())
        timestamps = price_df["timestamp"].unique()

        # If day column present, keep (day, timestamp) pairs in order
        if "day" in price_df.columns:
            ts_pairs = (price_df[["day", "timestamp"]]
                        .drop_duplicates()
                        .sort_values(["day", "timestamp"])
                        .itertuples(index=False))
            ordered_ts = list(ts_pairs)  # list of (day, timestamp) namedtuples
        else:
            ordered_ts = sorted(timestamps)

        # Build a fast price lookup: (timestamp, product) → row
        price_lookup = price_df.set_index(["timestamp", "product"])

        # Per-product state
        positions: dict[str, int] = {p: 0 for p in products}
        cost_bases: dict[str, float] = {p: 0.0 for p in products}
        realized_pnls: dict[str, float] = {p: 0.0 for p in products}

        rows = []
        for ts_entry in ordered_ts:
            if isinstance(ts_entry, tuple) or hasattr(ts_entry, '_fields'):
                # namedtuple from itertuples
                ts = ts_entry.timestamp
            else:
                ts = ts_entry

            for product in products:
                try:
                    prow = price_lookup.loc[(ts, product)]
                except KeyError:
                    warnings.warn(f"No price row for ({ts}, {product}) — skipping.")
                    continue

                # Handle duplicate index entries (take first)
                if isinstance(prow, pd.DataFrame):
                    prow = prow.iloc[0]

                bid1 = prow.get("bid_price_1") if hasattr(prow, "get") else prow["bid_price_1"]
                ask1 = prow.get("ask_price_1") if hasattr(prow, "get") else prow["ask_price_1"]
                mid = prow.get("mid_price") if hasattr(prow, "get") else prow["mid_price"]

                # Apply all trades at this (timestamp, product)
                trades_now = trade_index.get((ts, product), [])
                trade_executed = bool(trades_now)
                last_trade_price = float("nan")
                last_trade_qty = float("nan")

                for trade in trades_now:
                    signed_qty = self._infer_direction(
                        trade.price, trade.quantity, bid1, ask1, mid
                    )
                    last_trade_price = trade.price
                    last_trade_qty = signed_qty

                    # Check position limits (warn only)
                    if product in self.position_limits:
                        new_pos = positions[product] + signed_qty
                        limit = self.position_limits[product]
                        if abs(new_pos) > limit:
                            warnings.warn(
                                f"{product}: position {new_pos} exceeds limit {limit} "
                                f"at timestamp {ts}."
                            )

                    self._update_position(
                        product, signed_qty, trade.price,
                        positions, cost_bases, realized_pnls
                    )

                # Mark-to-market using CURRENT mid_price (no lookahead)
                pos = positions[product]
                realized = realized_pnls[product]
                cb = cost_bases[product]

                if pos != 0 and pd.notna(mid):
                    avg_entry = cb / pos
                    unrealized = pos * (mid - avg_entry)
                else:
                    avg_entry = float("nan")
                    unrealized = 0.0

                rows.append({
                    "timestamp": ts,
                    "product": product,
                    "position": pos,
                    "avg_entry_price": avg_entry if pos != 0 else float("nan"),
                    "realized_pnl": realized,
                    "unrealized_pnl": unrealized,
                    "total_pnl": realized + unrealized,
                    "mid_price": mid,
                    "bid_price_1": bid1,
                    "ask_price_1": ask1,
                    "trade_executed": trade_executed,
                    "trade_price": last_trade_price,
                    "trade_qty": last_trade_qty,
                })

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Average-cost position update (handles opens, adds, reduces, flips)
    # ------------------------------------------------------------------

    def _update_position(self, product: str, signed_qty: int, exec_price: float,
                         positions: dict, cost_bases: dict, realized_pnls: dict) -> None:
        pos = positions[product]
        cb = cost_bases[product]
        realized = realized_pnls[product]

        if pos == 0:
            # Opening new position
            positions[product] = signed_qty
            cost_bases[product] = signed_qty * exec_price
            return

        same_direction = (pos > 0 and signed_qty > 0) or (pos < 0 and signed_qty < 0)

        if same_direction:
            # Adding to existing position
            positions[product] += signed_qty
            cost_bases[product] += signed_qty * exec_price
            return

        # Reducing or flipping
        closing_qty = min(abs(signed_qty), abs(pos))
        avg_cost = cb / pos  # signed average cost per unit

        # Realized PnL: closing_qty units closed at exec_price vs avg_cost
        # For a long position (pos > 0), selling (signed_qty < 0):
        #   PnL = closing_qty * (exec_price - avg_cost)
        # For a short position (pos < 0), buying (signed_qty > 0):
        #   PnL = closing_qty * (avg_cost - exec_price)  (avg_cost is negative)
        #   = closing_qty * -(exec_price - avg_cost) but avg_cost is negative
        # Unified formula: sign(pos) * closing_qty * (exec_price - avg_cost)
        realized += np.sign(pos) * closing_qty * (exec_price - avg_cost)

        # Reduce cost basis proportionally
        remaining_pos = abs(pos) - closing_qty
        if abs(pos) > 0:
            cost_bases[product] = cb * (remaining_pos / abs(pos))
        else:
            cost_bases[product] = 0.0

        new_pos = pos + signed_qty
        positions[product] = new_pos
        realized_pnls[product] = realized

        # If position flipped, open new position at exec_price
        if new_pos != 0 and (new_pos * pos < 0):
            # The flip: remaining qty opens in the opposite direction
            positions[product] = new_pos
            cost_bases[product] = new_pos * exec_price

    # ------------------------------------------------------------------
    # Metrics computation
    # ------------------------------------------------------------------

    def _compute_metrics(self, df: pd.DataFrame) -> dict:
        products = sorted(df["product"].unique())

        # Combined PnL series (sum across products per timestamp)
        combined = df.groupby("timestamp")["total_pnl"].sum().sort_index()
        final_pnl = combined.iloc[-1] if len(combined) > 0 else 0.0

        # Sharpe: based on per-tick delta PnL
        delta = combined.diff().dropna()
        if delta.std() > 0:
            n_ticks = len(combined)
            sharpe = (delta.mean() / delta.std()) * np.sqrt(n_ticks)
        else:
            sharpe = float("nan")

        # Max drawdown on combined cumulative PnL
        running_max = combined.cummax()
        drawdown = combined - running_max
        max_drawdown = drawdown.min()

        # Trade-level stats
        trade_rows = df[df["trade_executed"]].copy()
        total_trades = len(trade_rows)
        avg_trade_size = trade_rows["trade_qty"].abs().mean() if total_trades > 0 else float("nan")

        # Win rate: % of trades that increased realized_pnl vs prior row for same product
        win_count = 0
        for product in products:
            prod_rows = df[df["product"] == product].sort_values("timestamp")
            trade_mask = prod_rows["trade_executed"]
            if trade_mask.any():
                realized = prod_rows["realized_pnl"]
                delta_realized = realized.diff()
                wins = (delta_realized[trade_mask] > 0).sum()
                win_count += wins
        win_rate = (win_count / total_trades * 100) if total_trades > 0 else float("nan")

        # Per-product breakdown
        per_product = {}
        for product in products:
            sub = df[df["product"] == product].sort_values("timestamp")
            sub_trades = sub[sub["trade_executed"]]
            n_trades = len(sub_trades)

            sub_combined = sub["total_pnl"]
            sub_final = sub_combined.iloc[-1] if len(sub_combined) > 0 else 0.0
            sub_delta = sub_combined.diff().dropna()
            if sub_delta.std() > 0:
                sub_sharpe = (sub_delta.mean() / sub_delta.std()) * np.sqrt(len(sub_combined))
            else:
                sub_sharpe = float("nan")

            sub_running_max = sub_combined.cummax()
            sub_dd = (sub_combined - sub_running_max).min()

            sub_avg_size = sub_trades["trade_qty"].abs().mean() if n_trades > 0 else float("nan")

            sub_win = 0
            if n_trades > 0:
                realized = sub["realized_pnl"]
                delta_r = realized.diff()
                sub_win = (delta_r[sub["trade_executed"]] > 0).sum()
            sub_win_rate = (sub_win / n_trades * 100) if n_trades > 0 else float("nan")

            per_product[product] = {
                "total_pnl": sub_final,
                "final_position": int(sub["position"].iloc[-1]) if len(sub) > 0 else 0,
                "total_trades": n_trades,
                "avg_trade_size": sub_avg_size,
                "max_drawdown": sub_dd,
                "sharpe_ratio": sub_sharpe,
                "win_rate": sub_win_rate,
            }

        return {
            "total_pnl": final_pnl,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_drawdown,
            "win_rate": win_rate,
            "total_trades": total_trades,
            "avg_trade_size": avg_trade_size,
            "avg_trade_pnl": (final_pnl / total_trades) if total_trades > 0 else float("nan"),
            "per_product": per_product,
        }

    def _print_metrics(self, m: dict) -> None:
        print("=" * 50)
        print("BACKTEST RESULTS")
        print("=" * 50)
        print(f"  Total PnL:       {m['total_pnl']:>12.2f}")
        print(f"  Sharpe Ratio:    {m['sharpe_ratio']:>12.3f}")
        print(f"  Max Drawdown:    {m['max_drawdown']:>12.2f}")
        print(f"  Win Rate:        {m['win_rate']:>11.1f}%")
        print(f"  Total Trades:    {m['total_trades']:>12d}")
        print(f"  Avg Trade Size:  {m['avg_trade_size']:>12.2f}")
        print(f"  Avg Trade PnL:   {m['avg_trade_pnl']:>12.2f}")
        print()
        for product, pm in m["per_product"].items():
            print(f"  [{product}]")
            print(f"    PnL:          {pm['total_pnl']:>10.2f}")
            print(f"    Final Pos:    {pm['final_position']:>10d}")
            print(f"    Trades:       {pm['total_trades']:>10d}")
            print(f"    Avg Size:     {pm['avg_trade_size']:>10.2f}")
            print(f"    Max DD:       {pm['max_drawdown']:>10.2f}")
            print(f"    Win Rate:     {pm['win_rate']:>9.1f}%")
        print("=" * 50)
