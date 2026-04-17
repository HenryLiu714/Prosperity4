"""
Deep-dive on osmium-style (fair=10000) products. Combines:
  - Tutorial EMERALDS (2 × 10000-tick days, iid around 10000)
  - Live osmium day-0 (1 × 1000-tick day)

Questions to answer:
  1. Is the level really iid? (Ljung-Box-style diagnostics on many lags)
  2. Is the residual distribution symmetric / normal / fat-tailed?
  3. Does spread / book imbalance / tape flow predict next-tick Δmid?
  4. Is there time-of-day structure (volatility buckets)?
  5. Are extreme residuals "sticky" (regime) or do they revert fast?
  6. Does mid distribute uniformly across integer levels, or cluster?
  7. Anything in higher-order / nonlinear autocorrelation (|Δmid| structure)?
"""
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")


# ---------- Load data ----------

def load_emeralds():
    rows = []
    base = Path("Data/TUTORIAL_ROUND_1")
    for d in [-2, -1]:
        p = pd.read_csv(base / f"prices_round_0_day_{d}.csv", sep=";")
        t = pd.read_csv(base / f"trades_round_0_day_{d}.csv", sep=";")
        p = p[p["product"] == "EMERALDS"].copy()
        t = t[t["symbol"] == "EMERALDS"].copy()
        rows.append((d, p, t))
    return rows

def load_osmium():
    p = pd.read_csv("Data/ROUND_1_LIVE/prices_live.csv", sep=";")
    t = pd.read_csv("Data/ROUND_1_LIVE/trades_live.csv", sep=";")
    p = p[(p["product"] == "ASH_COATED_OSMIUM") & (p["mid_price"] > 0)].copy()
    t = t[t["symbol"] == "ASH_COATED_OSMIUM"].copy()
    return [(0, p, t)]


# ---------- Analyses ----------

def describe_level(label: str, mid: pd.Series, fair: float = 10000):
    mid = mid.dropna().astype(float)
    n = len(mid)
    dev = mid - fair
    print(f"  {label}: n={n}")
    print(f"    mid  mean={mid.mean():10.4f}  std={mid.std():7.3f}  "
          f"min={mid.min():7.1f}  max={mid.max():7.1f}")
    print(f"    dev  (mid-{fair})  mean={dev.mean():+6.3f}  std={dev.std():6.3f}")
    skew = ((dev - dev.mean())**3).mean() / (dev.std()**3) if dev.std() > 0 else 0
    kurt = ((dev - dev.mean())**4).mean() / (dev.std()**4) - 3 if dev.std() > 0 else 0
    print(f"         skew={skew:+6.3f}   excess_kurt={kurt:+6.3f}  "
          f"(0 = normal)")
    # Integer-level value counts
    rounded = mid.round().value_counts().sort_index()
    dev_rounded = (rounded.index - fair).astype(int)
    print(f"    Level counts (top 7 most common):")
    top7 = rounded.sort_values(ascending=False).head(7)
    for lvl, cnt in top7.items():
        frac = cnt / n
        print(f"      {int(lvl):>5d}  (dev {int(lvl-fair):+3d})  n={cnt:>5d}  ({frac*100:4.1f}%)")


def autocorr_diagnostic(label: str, mid: pd.Series):
    mid = mid.dropna().astype(float).values
    if len(mid) < 3:
        return
    dmid = np.diff(mid)
    # Autocorrelation of mid levels
    print(f"  {label}: lag autocorrelations")
    print(f"    {'lag':>3s} {'r(mid)':>8s} {'r(Δmid)':>9s} {'r(|Δmid|)':>10s}")
    for lag in [1, 2, 3, 5, 10, 20, 50, 100]:
        if len(mid) > lag:
            r_mid = np.corrcoef(mid[:-lag], mid[lag:])[0, 1]
        else:
            r_mid = np.nan
        if len(dmid) > lag:
            r_d = np.corrcoef(dmid[:-lag], dmid[lag:])[0, 1]
            r_absd = np.corrcoef(np.abs(dmid[:-lag]), np.abs(dmid[lag:]))[0, 1]
        else:
            r_d = r_absd = np.nan
        print(f"    {lag:>3d} {r_mid:+8.3f} {r_d:+9.3f} {r_absd:+10.3f}")


def ljung_box(mid: pd.Series, lags: int = 20):
    """Simple Ljung-Box-like statistic on Δmid."""
    dmid = mid.dropna().astype(float).diff().dropna().values
    n = len(dmid)
    Q = 0.0
    for k in range(1, lags + 1):
        r = np.corrcoef(dmid[:-k], dmid[k:])[0, 1] if len(dmid) > k else 0
        Q += r * r / (n - k)
    Q = n * (n + 2) * Q
    # chi-square(lags) critical @ 95% ≈ lags + sqrt(2*lags)*1.645
    return Q


def book_signal_test(label: str, px: pd.DataFrame):
    """Does book imbalance / spread predict next-tick Δmid?"""
    px = px[px["mid_price"] > 0].copy().reset_index(drop=True)
    px["next_dmid"] = px["mid_price"].shift(-1) - px["mid_price"]
    px["bid_vol_tot"] = px[["bid_volume_1", "bid_volume_2", "bid_volume_3"]].sum(axis=1, min_count=1)
    px["ask_vol_tot"] = px[["ask_volume_1", "ask_volume_2", "ask_volume_3"]].sum(axis=1, min_count=1)
    px["imb"] = px["bid_vol_tot"] / (px["bid_vol_tot"] + px["ask_vol_tot"])
    px["spread"] = px["ask_price_1"] - px["bid_price_1"]
    px["dev"] = px["mid_price"] - 10000

    sub = px.dropna(subset=["next_dmid", "imb", "spread", "dev"])
    print(f"  {label}: n={len(sub)}")
    def rho(a, b):
        if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
            return np.nan
        return np.corrcoef(a, b)[0, 1]
    print(f"    corr(imb,      next_dmid) = {rho(sub['imb'], sub['next_dmid']):+.4f}")
    print(f"    corr(spread,   next_dmid) = {rho(sub['spread'], sub['next_dmid']):+.4f}")
    print(f"    corr(dev,      next_dmid) = {rho(sub['dev'], sub['next_dmid']):+.4f}  "
          f"(negative = reversion)")
    print(f"    corr(bid_vol1, next_dmid) = {rho(sub['bid_volume_1'], sub['next_dmid']):+.4f}")
    print(f"    corr(ask_vol1, next_dmid) = {rho(sub['ask_volume_1'], sub['next_dmid']):+.4f}")


def tape_flow_test(label: str, px: pd.DataFrame, tr: pd.DataFrame):
    """Does aggressor-side net volume in last N ticks predict next Δmid?"""
    px = px[px["mid_price"] > 0].copy().reset_index(drop=True)
    px["next_dmid"] = px["mid_price"].shift(-1) - px["mid_price"]
    # Classify each tape trade as buy (at or above ask) / sell (at or below bid) / mid
    if len(tr) == 0:
        print(f"  {label}: no tape trades (submission-only log)")
        return
    if "symbol" in tr.columns and "product" not in tr.columns:
        tr = tr.rename(columns={"symbol": "product"})
    px_by_ts = px.set_index("timestamp")
    tr = tr.copy()
    sides = []
    for _, t in tr.iterrows():
        ts = t.timestamp
        if ts not in px_by_ts.index:
            sides.append(0); continue
        row = px_by_ts.loc[ts]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        if t.price >= row["ask_price_1"]:
            sides.append(+1)  # aggressive buy
        elif t.price <= row["bid_price_1"]:
            sides.append(-1)  # aggressive sell
        else:
            sides.append(0)
    tr["side"] = sides
    tr["signed_vol"] = tr["side"] * tr["quantity"]

    # Aggregate to timestamp-level signed flow
    flow = tr.groupby("timestamp")["signed_vol"].sum().rename("flow")
    px = px.merge(flow, left_on="timestamp", right_index=True, how="left")
    px["flow"] = px["flow"].fillna(0)
    # Flow over last 3 ticks
    px["flow_3"] = px["flow"].rolling(3, min_periods=1).sum()
    sub = px.dropna(subset=["next_dmid", "flow_3"])
    if len(sub) < 2:
        print(f"  {label}: too few rows after join"); return
    rho = np.corrcoef(sub["flow_3"], sub["next_dmid"])[0, 1]
    print(f"  {label}: corr(3-tick signed tape flow, next Δmid) = {rho:+.4f}")

    # Also: does current residual (dev) correlate with recent net flow?
    px["dev"] = px["mid_price"] - 10000
    sub2 = px.dropna(subset=["dev", "flow_3"])
    if len(sub2) >= 2:
        rho2 = np.corrcoef(sub2["flow_3"], sub2["dev"])[0, 1]
        print(f"        corr(3-tick signed flow, current dev)   = {rho2:+.4f}")


def time_of_day_vol(label: str, mid: pd.Series, n_buckets: int = 10):
    mid = mid.dropna().astype(float).reset_index(drop=True)
    N = len(mid)
    dmid = mid.diff().dropna()
    buckets = np.array_split(dmid.values, n_buckets)
    print(f"  {label}: Δmid volatility by decile")
    for i, b in enumerate(buckets):
        if len(b) > 0:
            print(f"    bucket {i+1}: n={len(b):>5d}  "
                  f"std={b.std():6.3f}  |Δmid|_mean={np.abs(b).mean():5.3f}")


def reversion_dynamics(label: str, mid: pd.Series):
    """For each starting dev level, what's the expected dev 1, 3, 10 ticks later?"""
    mid = mid.dropna().astype(float).reset_index(drop=True)
    dev = mid - 10000
    print(f"  {label}: conditional E[dev(t+k)] given dev(t)")
    print(f"    {'dev(t)':>8s}  {'count':>6s}  "
          f"{'E[dev(t+1)]':>11s}  {'E[dev(t+3)]':>11s}  {'E[dev(t+10)]':>12s}")
    for lo, hi in [(-10, -5), (-5, -2), (-2, -0.5), (-0.5, 0.5),
                   (0.5, 2), (2, 5), (5, 10)]:
        mask = (dev > lo) & (dev <= hi)
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        e1 = [dev.iloc[i+1] for i in idx if i+1 < len(dev)]
        e3 = [dev.iloc[i+3] for i in idx if i+3 < len(dev)]
        e10 = [dev.iloc[i+10] for i in idx if i+10 < len(dev)]
        print(f"    ({lo:+.1f},{hi:+.1f}]  {len(idx):>6d}  "
              f"{np.mean(e1):+11.3f}  {np.mean(e3):+11.3f}  {np.mean(e10):+12.3f}")


# ---------- Run ----------

print("=" * 70)
print("DATA OVERVIEW")
print("=" * 70)
emd = load_emeralds()
osm = load_osmium()
for d, p, t in emd:
    print(f"  EMERALDS day {d:>2d}: {len(p)} rows, {len(t)} tape trades")
for d, p, t in osm:
    print(f"  OSMIUM   day {d:>2d}: {len(p)} rows, {len(t)} own-trades (no tape)")
print()

# Pool all EMERALDS mids into one series (resets per day so autocorr at junction is noisy;
# for this sample size it doesn't matter much).
em_mid = pd.concat([p["mid_price"].reset_index(drop=True) for _, p, _ in emd], ignore_index=True)
os_mid = osm[0][1]["mid_price"].reset_index(drop=True)

print("=" * 70)
print("LEVEL DISTRIBUTION")
print("=" * 70)
describe_level("EMERALDS (tutorial, 2 days)", em_mid)
describe_level("OSMIUM   (live, 1 day)",       os_mid)
print()

print("=" * 70)
print("AUTOCORRELATION DIAGNOSTICS")
print("=" * 70)
autocorr_diagnostic("EMERALDS", em_mid)
print()
autocorr_diagnostic("OSMIUM",   os_mid)
print()
print(f"  Ljung-Box(20) Δmid:  EMERALDS={ljung_box(em_mid, 20):.2f}  "
      f"OSMIUM={ljung_box(os_mid, 20):.2f}  (chi2(20)_95% ≈ 31.4)")
print()

print("=" * 70)
print("REVERSION DYNAMICS")
print("=" * 70)
reversion_dynamics("EMERALDS", em_mid)
print()
reversion_dynamics("OSMIUM",   os_mid)
print()

print("=" * 70)
print("BOOK SIGNALS vs NEXT Δmid")
print("=" * 70)
for d, p, _ in emd:
    book_signal_test(f"EMERALDS day {d:>2d}", p)
for d, p, _ in osm:
    book_signal_test(f"OSMIUM   day {d:>2d}", p)
print()

print("=" * 70)
print("TAPE FLOW vs NEXT Δmid (emeralds only; osmium tape unavailable)")
print("=" * 70)
for d, p, t in emd:
    tape_flow_test(f"EMERALDS day {d:>2d}", p, t)
for d, p, t in osm:
    tape_flow_test(f"OSMIUM   day {d:>2d}", p, t)
print()

print("=" * 70)
print("TIME-OF-DAY VOLATILITY")
print("=" * 70)
for d, p, _ in emd:
    time_of_day_vol(f"EMERALDS day {d:>2d}", p["mid_price"])
for d, p, _ in osm:
    time_of_day_vol(f"OSMIUM   day {d:>2d}", p["mid_price"])
