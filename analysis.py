"""
R1 data pattern analysis. Validates the two key structural findings:

  (a) PEPPER  — the linear-trend formula `fv = day_base + 0.001*ts` (R² ≈ 0.9999
                on each of the 3 R1 days). day_base increments by +1000 per day.

  (b) OSMIUM  — AR(1)-style persistence: r(mid, lag-1) = +0.65..+0.79 across
                days, slow decay to r(mid, lag-100) = +0.46..+0.65. Consistent
                with a "slow-moving fair value + iid microstructure noise" model.

  (c) Tape-trade aggressor diagnostics per day.

Run:  python analysis.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path("Data/ROUND_1")
DAYS = [-2, -1, 0]

def load_day(d):
    p = pd.read_csv(DATA / f"prices_round_1_day_{d}.csv", sep=";")
    t = pd.read_csv(DATA / f"trades_round_1_day_{d}.csv", sep=";")
    # drop empty book rows
    p = p[p["mid_price"] > 0].reset_index(drop=True)
    return p, t

# ----------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------
print("=" * 70); print("FILES"); print("=" * 70)
for d in DAYS:
    p, t = load_day(d)
    print(f"  day {d:>2d}: {len(p):>5d} price rows, {len(t):>4d} tape trades, "
          f"products={sorted(p['product'].unique())}")
print()

# ----------------------------------------------------------------------
# (a) PEPPER linear trend across all 3 days
# ----------------------------------------------------------------------
print("=" * 70); print("PEPPER: linear trend check"); print("=" * 70)
for d in DAYS:
    p, _ = load_day(d)
    sub = p[p["product"] == "INTARIAN_PEPPER_ROOT"].copy()
    mid = sub["mid_price"].astype(float)
    ts = sub["timestamp"].astype(float)
    slope, intercept = np.polyfit(ts, mid, 1)
    resid = mid - (slope * ts + intercept)
    r2 = 1 - (resid ** 2).sum() / ((mid - mid.mean()) ** 2).sum()
    print(f"  day {d:>2d}: mid = {intercept:>10.4f} + {slope:.7f}*ts   "
          f"R^2={r2:.6f}   resid_std={resid.std():.3f}")
    # snap intercept to nearest multiple of 1000
    snap = round(intercept / 1000) * 1000
    print(f"          => snapped day_base = {snap}  (intercept - snap = {intercept - snap:+.3f})")
    # Expected fv at ts=0 and ts=999900:
    print(f"          fv at ts=0      = {intercept:.3f}")
    print(f"          fv at ts=999900 = {intercept + slope * 999900:.3f}")

print()
# Are day_bases equally spaced by 1000?
intercepts = []
for d in DAYS:
    p, _ = load_day(d)
    sub = p[p["product"] == "INTARIAN_PEPPER_ROOT"].copy()
    slope, intercept = np.polyfit(sub["timestamp"].astype(float),
                                   sub["mid_price"].astype(float), 1)
    intercepts.append((d, intercept))
print(f"  Inter-day increments:")
for i in range(1, len(intercepts)):
    dd = intercepts[i][0] - intercepts[i-1][0]
    di = intercepts[i][1] - intercepts[i-1][1]
    print(f"    day {intercepts[i-1][0]:>2d} → {intercepts[i][0]:>2d}:  "
          f"Δintercept = {di:+.3f}  per day")
print()

# ----------------------------------------------------------------------
# (b) OSMIUM autocorrelation across 3 days
# ----------------------------------------------------------------------
print("=" * 70); print("OSMIUM: autocorrelation and persistence"); print("=" * 70)
for d in DAYS:
    p, _ = load_day(d)
    sub = p[p["product"] == "ASH_COATED_OSMIUM"].copy()
    mid = sub["mid_price"].astype(float).values
    dmid = np.diff(mid)
    print(f"\n  day {d:>2d}  (n={len(mid)})")
    print(f"    mid mean={mid.mean():.3f}  std={mid.std():.3f}  "
          f"min={mid.min():.1f}  max={mid.max():.1f}")
    print(f"    dev (mid-10000): mean={mid.mean()-10000:+.3f}  "
          f"std={(mid-10000).std():.3f}")
    print(f"    lag  r(mid)   r(Δmid)")
    for lag in [1, 2, 3, 5, 10, 20, 50, 100, 500]:
        rm = (np.corrcoef(mid[:-lag], mid[lag:])[0, 1] if len(mid) > lag else np.nan)
        rd = (np.corrcoef(dmid[:-lag], dmid[lag:])[0, 1] if len(dmid) > lag else np.nan)
        print(f"    {lag:>4d}  {rm:+6.3f}  {rd:+7.3f}")

# ----------------------------------------------------------------------
# (c) OSMIUM: conditional reversion across 3 days
# ----------------------------------------------------------------------
print()
print("=" * 70); print("OSMIUM: conditional E[dev(t+k)] given dev(t)"); print("=" * 70)
for d in DAYS:
    p, _ = load_day(d)
    sub = p[p["product"] == "ASH_COATED_OSMIUM"].copy()
    dev = sub["mid_price"].astype(float).reset_index(drop=True) - 10000
    print(f"\n  day {d:>2d}:")
    print(f"    {'dev(t) bucket':>18s}  {'n':>6s}  "
          f"{'E[dev(t+1)]':>12s}  {'E[dev(t+10)]':>13s}  {'E[dev(t+100)]':>14s}")
    for lo, hi in [(-20, -5), (-5, -2), (-2, -0.5), (-0.5, 0.5),
                    (0.5, 2), (2, 5), (5, 20)]:
        mask = (dev > lo) & (dev <= hi)
        idx = np.where(mask.values)[0]
        if len(idx) == 0:
            continue
        future = lambda k: [dev.iloc[i+k] for i in idx if i+k < len(dev)]
        e1 = np.mean(future(1)); e10 = np.mean(future(10)); e100 = np.mean(future(100))
        print(f"    ({lo:+.1f},{hi:+.1f}]          {len(idx):>6d}  "
              f"{e1:+12.3f}  {e10:+13.3f}  {e100:+14.3f}")

# ----------------------------------------------------------------------
# (d) Tape trade aggressor side on R1 data
# ----------------------------------------------------------------------
print()
print("=" * 70); print("TAPE TRADE AGGRESSOR SIDE"); print("=" * 70)
for d in DAYS:
    p, t = load_day(d)
    px_by = p.set_index(["timestamp", "product"])
    for product in ["INTARIAN_PEPPER_ROOT", "ASH_COATED_OSMIUM"]:
        tt = t[t["symbol"] == product].copy()
        buy_cnt = sell_cnt = mid_cnt = 0
        total_abs_dev = 0.0
        for _, row in tt.iterrows():
            try:
                prow = px_by.loc[(row.timestamp, product)]
                if isinstance(prow, pd.DataFrame): prow = prow.iloc[0]
            except KeyError:
                continue
            if row.price >= prow["ask_price_1"]:
                sell_cnt += 1   # aggressive lift of ask = market buy
            elif row.price <= prow["bid_price_1"]:
                buy_cnt += 1
            else:
                mid_cnt += 1
            total_abs_dev += abs(row.price - prow["mid_price"])
        n = len(tt)
        if n == 0:
            continue
        print(f"  day {d:>2d} {product:25s}  trades={n:>4d}  "
              f"aggr_buys={sell_cnt:>4d}  aggr_sells={buy_cnt:>4d}  "
              f"inside={mid_cnt:>3d}  avg|px-mid|={total_abs_dev/n:>5.2f}")
