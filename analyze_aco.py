import pandas as pd
import numpy as np
from pathlib import Path

DATA = Path("/home/henry/Projects/Prosperity4/Data/ROUND_1/ROUND1")
PRODUCT = "ASH_COATED_OSMIUM"

# ── Load data ──────────────────────────────────────────────────────────
price_files = sorted(DATA.glob("prices_round_1_day_*.csv"))
trade_files = sorted(DATA.glob("trades_round_1_day_*.csv"))

prices_all = []
for f in price_files:
    df = pd.read_csv(f, sep=";")
    prices_all.append(df)
prices = pd.concat(prices_all, ignore_index=True)
prices = prices[prices["product"] == PRODUCT].copy()
prices = prices.sort_values(["day", "timestamp"]).reset_index(drop=True)

trades_all = []
for f in trade_files:
    df = pd.read_csv(f, sep=";")
    day_num = int(f.stem.split("_")[-1])
    df["day"] = day_num
    trades_all.append(df)
trades = pd.concat(trades_all, ignore_index=True)
trades = trades[trades["symbol"] == PRODUCT].copy()
trades = trades.sort_values(["day", "timestamp"]).reset_index(drop=True)

print(f"Loaded {len(prices)} price rows and {len(trades)} trade rows for {PRODUCT}")
print(f"Days in prices: {sorted(prices['day'].unique())}")
print(f"Days in trades: {sorted(trades['day'].unique())}")
for d in sorted(prices['day'].unique()):
    sub = prices[prices['day'] == d]
    print(f"  Day {d}: ts {sub['timestamp'].min()}-{sub['timestamp'].max()} ({len(sub)} ticks)")

# ── Data quality ───────────────────────────────────────────────────────
has_bid = prices['bid_price_1'].notna()
has_ask = prices['ask_price_1'].notna()
has_both = has_bid & has_ask
print(f"\nData quality: has_bid={has_bid.sum()}, has_ask={has_ask.sum()}, has_both={has_both.sum()}, neither={((~has_bid)&(~has_ask)).sum()}")
print(f"Rows with only ask (no bid): {(has_ask & ~has_bid).sum()}")
print(f"Rows with only bid (no ask): {(has_bid & ~has_ask).sum()}")

# Use only rows with both sides for most analysis
p = prices[has_both].copy().reset_index(drop=True)
print(f"Using {len(p)} rows with both bid and ask for analysis")

# Also show the ask-only / bid-only rows
ask_only = prices[has_ask & ~has_bid]
bid_only = prices[has_bid & ~has_ask]
if len(ask_only) > 0:
    print(f"\nAsk-only rows ({len(ask_only)}): ask_price_1 range [{ask_only['ask_price_1'].min()}, {ask_only['ask_price_1'].max()}]")
    print(f"  These have mid_price = ask/2 or similar artifact. Timestamps: {ask_only['timestamp'].head(5).tolist()}")
if len(bid_only) > 0:
    print(f"Bid-only rows ({len(bid_only)}): bid_price_1 range [{bid_only['bid_price_1'].min()}, {bid_only['bid_price_1'].max()}]")

print("\n" + "="*80)
print("1. BASIC STATS")
print("="*80)

p["spread"] = p["ask_price_1"] - p["bid_price_1"]
p["mid"] = (p["bid_price_1"] + p["ask_price_1"]) / 2  # recompute to be safe

mid = p["mid"]
print(f"Mid price: min={mid.min()}, max={mid.max()}, mean={mid.mean():.2f}, std={mid.std():.2f}, median={mid.median()}")

spread = p["spread"]
print(f"\nSpread (ask1 - bid1): min={spread.min()}, max={spread.max()}, mean={spread.mean():.2f}, median={spread.median()}, std={spread.std():.2f}")
print(f"Spread distribution:")
for pct in [10, 25, 50, 75, 90, 95, 99]:
    print(f"  {pct}th percentile: {spread.quantile(pct/100)}")
print(f"Spread value counts:")
for val, cnt in spread.value_counts().sort_index().items():
    print(f"  spread={val}: {cnt} times ({cnt/len(p)*100:.1f}%)")

# Tick-to-tick changes (within each day)
p["mid_diff"] = p.groupby("day")["mid"].diff()
changes = p["mid_diff"].dropna()
pct_change = (changes != 0).sum() / len(changes) * 100
print(f"\nMid price changes tick-to-tick: {pct_change:.1f}% of ticks see a change")
nz = changes[changes != 0]
print(f"When it changes, avg absolute move: {nz.abs().mean():.2f}, median: {nz.abs().median():.2f}")
print(f"Non-zero move distribution:")
tick_counts = nz.value_counts().sort_index()
for val, cnt in tick_counts.items():
    print(f"  {val:+.1f}: {cnt} times")

# Volume stats
for col in ["bid_volume_1", "ask_volume_1", "bid_volume_2", "ask_volume_2", "bid_volume_3", "ask_volume_3"]:
    valid = p[col].dropna()
    if len(valid) > 0:
        print(f"{col}: n={len(valid)}, mean={valid.mean():.1f}, median={valid.median()}, min={valid.min()}, max={valid.max()}")

print("\n" + "="*80)
print("2. AUTOCORRELATION OF RETURNS")
print("="*80)

returns = p["mid_diff"].dropna()
print(f"Returns: mean={returns.mean():.4f}, std={returns.std():.4f}")
print(f"\nAutocorrelation of mid_price returns (lag 1-20):")
for lag in range(1, 21):
    ac = returns.autocorr(lag=lag)
    bar = "#" * int(abs(ac) * 80)
    sign = "+" if ac > 0 else "-"
    print(f"  Lag {lag:2d}: {ac:+.4f}  {sign}{bar}")

lag1 = returns.autocorr(lag=1)
if lag1 < -0.05:
    print(f"\n>>> MEAN-REVERTING signal at lag 1 ({lag1:+.4f})!")
elif lag1 > 0.05:
    print(f"\n>>> MOMENTUM signal at lag 1 ({lag1:+.4f})!")
else:
    print(f"\n>>> Weak/no signal at lag 1 ({lag1:+.4f})")

print("\n" + "="*80)
print("3. WHO IS TRADING (Market Participants)")
print("="*80)

print(f"\nTotal trades: {len(trades)}")
print(f"Columns: {trades.columns.tolist()}")
print(f"\nFirst 10 trades:")
print(trades.head(10).to_string())

# Check what's in buyer/seller
print(f"\nBuyer NaN count: {trades['buyer'].isna().sum()}")
print(f"Seller NaN count: {trades['seller'].isna().sum()}")
print(f"Buyer unique (non-NaN): {trades['buyer'].dropna().unique()}")
print(f"Seller unique (non-NaN): {trades['seller'].dropna().unique()}")

# Trade stats regardless of buyer/seller
print(f"\nTrade quantity stats: mean={trades['quantity'].mean():.2f}, median={trades['quantity'].median()}, min={trades['quantity'].min()}, max={trades['quantity'].max()}")
print(f"Trade price stats: mean={trades['price'].mean():.2f}, std={trades['price'].std():.2f}, min={trades['price'].min()}, max={trades['price'].max()}")
print(f"Trade quantity distribution:")
for val, cnt in trades['quantity'].value_counts().sort_index().items():
    print(f"  qty={val}: {cnt} trades ({cnt/len(trades)*100:.1f}%)")

print(f"\nTrades per day:")
for d in sorted(trades['day'].unique()):
    sub = trades[trades['day'] == d]
    print(f"  Day {d}: {len(sub)} trades, total qty={sub['quantity'].sum()}, avg price={sub['price'].mean():.2f}")

# Time between trades
for d in sorted(trades['day'].unique()):
    sub = trades[trades['day'] == d]
    dt = sub['timestamp'].diff().dropna()
    print(f"  Day {d} inter-trade time: mean={dt.mean():.0f}, median={dt.median():.0f}, min={dt.min()}, max={dt.max()}")

print("\n" + "="*80)
print("4. TRADE DIRECTION CLASSIFICATION")
print("="*80)

classified = []
for day in sorted(trades["day"].unique()):
    day_trades = trades[trades["day"] == day]
    day_prices = p[p["day"] == day]

    for _, trade in day_trades.iterrows():
        ts = trade["timestamp"]
        mask = day_prices["timestamp"] <= ts
        if mask.any():
            pr = day_prices[mask].iloc[-1]
            bid1 = pr["bid_price_1"]
            ask1 = pr["ask_price_1"]
            mid_val = pr["mid"]
            tp = trade["price"]

            if tp >= ask1:
                direction = "BUY"
            elif tp <= bid1:
                direction = "SELL"
            elif tp > mid_val:
                direction = "BUY_LIKELY"
            elif tp < mid_val:
                direction = "SELL_LIKELY"
            else:
                direction = "AT_MID"

            classified.append({
                "day": day, "timestamp": ts, "price": tp, "quantity": trade["quantity"],
                "bid1": bid1, "ask1": ask1, "mid": mid_val, "direction": direction
            })

cdf = pd.DataFrame(classified)
print(f"\nClassified {len(cdf)} / {len(trades)} trades:")
print(cdf["direction"].value_counts().to_string())

print(f"\nAvg trade price vs mid by direction:")
for d in cdf["direction"].unique():
    sub = cdf[cdf["direction"] == d]
    print(f"  {d}: avg_price={sub['price'].mean():.2f}, avg_mid={sub['mid'].mean():.2f}, diff={sub['price'].mean()-sub['mid'].mean():+.2f}, n={len(sub)}")

# Trade direction over time - is there a pattern?
print(f"\nBuy vs Sell balance by day:")
for d in sorted(cdf["day"].unique()):
    sub = cdf[cdf["day"] == d]
    buys = sub[sub["direction"].isin(["BUY", "BUY_LIKELY"])]
    sells = sub[sub["direction"].isin(["SELL", "SELL_LIKELY"])]
    print(f"  Day {d}: buys={len(buys)} (qty={buys['quantity'].sum()}), sells={len(sells)} (qty={sells['quantity'].sum()})")

# Do trades cluster in time?
print(f"\nTrade clustering: trades per 100k timestamp bucket:")
for d in sorted(cdf["day"].unique()):
    sub = cdf[cdf["day"] == d]
    sub = sub.copy()
    sub["ts_bucket"] = (sub["timestamp"] // 100000) * 100000
    bucket_counts = sub.groupby("ts_bucket").size()
    print(f"  Day {d}: {bucket_counts.to_dict()}")

print("\n" + "="*80)
print("5. ORDER BOOK IMBALANCE → NEXT TICK PREDICTION")
print("="*80)

p["imbalance"] = p["bid_volume_1"] / (p["bid_volume_1"] + p["ask_volume_1"])
p["next_return"] = p.groupby("day")["mid"].transform(lambda x: x.shift(-1) - x)

valid = p.dropna(subset=["imbalance", "next_return"]).copy()
corr = valid["imbalance"].corr(valid["next_return"])
print(f"Correlation(imbalance, next_tick_return): {corr:.4f}")

# Bin imbalance - use duplicates='drop' to handle ties
try:
    valid["imb_bin"] = pd.qcut(valid["imbalance"], 5, labels=["Q1_sell", "Q2", "Q3_mid", "Q4", "Q5_buy"], duplicates='drop')
except:
    valid["imb_bin"] = pd.cut(valid["imbalance"], 5, labels=["Q1_sell", "Q2", "Q3_mid", "Q4", "Q5_buy"])

print("\nAvg next-tick return by imbalance bin:")
imb_ret = valid.groupby("imb_bin", observed=True)["next_return"].agg(["mean", "std", "count"])
print(imb_ret.to_string())

# Multi-tick forward returns
for horizon in [1, 5, 10, 20, 50]:
    p[f"fwd_{horizon}"] = p.groupby("day")["mid"].transform(lambda x: x.shift(-horizon) - x)
    v = p.dropna(subset=["imbalance", f"fwd_{horizon}"])
    c = v["imbalance"].corr(v[f"fwd_{horizon}"])
    print(f"Correlation(imbalance, {horizon}-tick fwd return): {c:.4f}")

print("\n" + "="*80)
print("6. SPREAD PATTERNS")
print("="*80)

print(f"Spread stats: mean={spread.mean():.2f}, unique values: {sorted(spread.unique())}")

# Does spread predict volatility or direction?
valid_sp = p.dropna(subset=["spread", "next_return"]).copy()
corr_dir = valid_sp["spread"].corr(valid_sp["next_return"])
corr_abs = valid_sp["spread"].corr(valid_sp["next_return"].abs())
print(f"Correlation(spread, next_return): {corr_dir:.4f}")
print(f"Correlation(spread, |next_return|): {corr_abs:.4f}")

print(f"\nAvg next-tick return by spread level:")
spread_groups = valid_sp.groupby("spread")["next_return"].agg(["mean", "std", "count"])
print(spread_groups.to_string())

for d in sorted(p["day"].unique()):
    sub = p[p["day"] == d]
    print(f"Day {d}: avg spread={sub['spread'].mean():.2f}, median={sub['spread'].median()}")

# Spread time series: does it widen/narrow at certain times?
print(f"\nSpread by time-of-day (every 100k timestamps):")
for d in sorted(p["day"].unique()):
    sub = p[p["day"] == d].copy()
    sub["ts_bucket"] = (sub["timestamp"] // 100000) * 100000
    avg_spread = sub.groupby("ts_bucket")["spread"].mean()
    print(f"  Day {d}: {avg_spread.to_dict()}")

print("\n" + "="*80)
print("7. PRICE LEVEL CLUSTERING / GRAVITY")
print("="*80)

mid_counts = p["mid"].value_counts().sort_values(ascending=False)
print("Top 20 most visited mid_price levels:")
for price, count in mid_counts.head(20).items():
    pct = count / len(p) * 100
    print(f"  {price}: {count} ticks ({pct:.1f}%)")

print(f"\nOverall mean mid: {p['mid'].mean():.2f}")
print(f"Overall median mid: {p['mid'].median():.2f}")
print(f"Mode: {p['mid'].mode().values}")

for d in sorted(p["day"].unique()):
    sub = p[p["day"] == d]
    print(f"Day {d}: mean={sub['mid'].mean():.2f}, median={sub['mid'].median():.2f}, std={sub['mid'].std():.2f}, min={sub['mid'].min()}, max={sub['mid'].max()}")

# Distribution in bins
print(f"\nMid price histogram (50-unit bins):")
bins = np.arange(p["mid"].min() - 25, p["mid"].max() + 75, 50)
hist, edges = np.histogram(p["mid"], bins=bins)
for i in range(len(hist)):
    if hist[i] > 0:
        bar = "#" * (hist[i] // 50)
        print(f"  [{edges[i]:.0f}, {edges[i+1]:.0f}): {hist[i]:5d}  {bar}")

# Bid/ask price levels
print(f"\nTop bid_price_1 levels:")
for val, cnt in p["bid_price_1"].value_counts().sort_values(ascending=False).head(10).items():
    print(f"  {val}: {cnt}")
print(f"\nTop ask_price_1 levels:")
for val, cnt in p["ask_price_1"].value_counts().sort_values(ascending=False).head(10).items():
    print(f"  {val}: {cnt}")

print("\n" + "="*80)
print("8. MOMENTUM vs MEAN-REVERSION AT DIFFERENT HORIZONS")
print("="*80)

# For each horizon h: compute h-tick returns, then see if past h-tick return predicts next h-tick return
print("Horizon analysis (within-day only):")
for horizon in [1, 2, 3, 5, 10, 20, 50, 100, 200]:
    all_past = []
    all_future = []
    for d in sorted(p["day"].unique()):
        sub = p[p["day"] == d]["mid"].values
        if len(sub) < 2 * horizon + 1:
            continue
        ret = np.diff(sub, n=1)  # 1-tick returns
        # h-tick returns
        h_ret = sub[horizon:] - sub[:-horizon]
        # past h-tick return -> future h-tick return
        for i in range(horizon, len(h_ret) - horizon):
            all_past.append(h_ret[i - horizon])  # past
            all_future.append(h_ret[i])  # current/future

    if len(all_past) > 10:
        all_past = np.array(all_past)
        all_future = np.array(all_future)
        corr_val = np.corrcoef(all_past, all_future)[0, 1]
        label = "MEAN-REVERT" if corr_val < -0.03 else ("MOMENTUM" if corr_val > 0.03 else "NEUTRAL")
        print(f"  Horizon {horizon:4d}: past→future corr = {corr_val:+.4f}  [{label}]  (n={len(all_past)})")

# Lag-specific analysis of 1-tick returns
print(f"\n1-tick return autocorrelation at various lags:")
for d in sorted(p["day"].unique()):
    sub_ret = p[p["day"] == d]["mid"].diff().dropna()
    print(f"  Day {d}:")
    for lag in [1, 2, 3, 5, 10, 20, 50]:
        ac = sub_ret.autocorr(lag=lag)
        print(f"    Lag {lag:3d}: {ac:+.4f}")

print("\n" + "="*80)
print("9. PROFIT AND LOSS COLUMN")
print("="*80)

pnl = prices["profit_and_loss"]
print(f"PnL: min={pnl.min()}, max={pnl.max()}, mean={pnl.mean():.2f}, nunique={pnl.nunique()}")
print(f"PnL at start/end of each day:")
for d in sorted(prices["day"].unique()):
    sub = prices[prices["day"] == d]
    print(f"  Day {d}: start={sub['profit_and_loss'].iloc[0]}, end={sub['profit_and_loss'].iloc[-1]}, min={sub['profit_and_loss'].min()}, max={sub['profit_and_loss'].max()}")

if (pnl == 0).all():
    print("\n>>> PnL is ALL ZEROS. This is placeholder data - PnL only shows for your submitted algorithm's trades.")
else:
    print(f"\n>>> PnL has non-zero values!")
    # Show PnL at regular intervals
    print("PnL trajectory (every 100k timestamps):")
    for d in sorted(prices["day"].unique()):
        sub = prices[prices["day"] == d]
        for ts in range(0, int(sub["timestamp"].max()) + 1, 100000):
            row = sub[sub["timestamp"] >= ts]
            if len(row) > 0:
                print(f"  Day {d}, ts {ts:>7d}: PnL={row.iloc[0]['profit_and_loss']:.2f}")

print("\n" + "="*80)
print("10. ADDITIONAL: TRADE IMPACT ANALYSIS")
print("="*80)

# How does price move after a trade?
print("Price movement after trades (using classified trades):")
for _, trade in cdf.iterrows():
    day_p = p[p["day"] == trade["day"]]
    mask_after = day_p["timestamp"] > trade["timestamp"]
    if mask_after.sum() >= 10:
        post = day_p[mask_after].head(10)
        # We just collect, then aggregate below
        pass

# Simplified: for each trade, what's the 1/5/10 tick return after?
impact = []
for _, trade in cdf.iterrows():
    day_p = p[p["day"] == trade["day"]]
    idx = day_p[day_p["timestamp"] >= trade["timestamp"]].index
    if len(idx) > 0:
        start_idx = idx[0]
        pos = day_p.index.get_loc(start_idx)
        mid_at = day_p.iloc[pos]["mid"]
        for h in [1, 5, 10, 20]:
            if pos + h < len(day_p):
                ret = day_p.iloc[pos + h]["mid"] - mid_at
                impact.append({"direction": trade["direction"], "horizon": h, "return": ret})

idf = pd.DataFrame(impact)
print("\nAvg price return after trade by direction and horizon:")
pivot = idf.groupby(["direction", "horizon"])["return"].agg(["mean", "count"])
print(pivot.to_string())

print("\n" + "="*80)
print("SUMMARY / KEY STRATEGIC FINDINGS")
print("="*80)

print(f"""
PRODUCT: {PRODUCT}
DATA: 3 days x 10,000 ticks = 30,000 rows, {len(p)} with two-sided quotes

1. PRICE: Oscillates around ~10,000. Range [{p['mid'].min()}, {p['mid'].max()}]. Std ~{p['mid'].std():.0f} per day.

2. SPREAD: Tight and very stable. Mean={spread.mean():.1f}, median={spread.median()}.
   Most common spread = {spread.mode().values[0]}.

3. MEAN REVERSION: Very strong lag-1 autocorrelation of {lag1:.4f}.
   This is a textbook mean-reverting microstructure. Price overshoots then corrects.

4. OPTIMAL STRATEGY IMPLICATION:
   - Strong negative lag-1 autocorr means: when price moves up, it tends to move back down next tick.
   - Market making should work well: post bids and asks around fair value.
   - Fair value estimate: use EMA or simple moving average of mid_price.
   - The -0.5 autocorrelation is suspiciously close to what you'd see from bid-ask bounce.

5. PARTICIPANTS: Buyer/seller fields are EMPTY for {PRODUCT}.
   Cannot identify individual bots. All trades are anonymous.

6. TRADE FLOW: Roughly balanced buys ({len(cdf[cdf['direction']=='BUY'])}) vs sells ({len(cdf[cdf['direction']=='SELL'])}).
   ~{len(trades)/3:.0f} trades/day, avg qty ~{trades['quantity'].mean():.1f}.

7. ORDER BOOK IMBALANCE: Correlation with next-tick return is {corr:.4f} (very weak).
   Imbalance is NOT a useful signal for this product.
""")
