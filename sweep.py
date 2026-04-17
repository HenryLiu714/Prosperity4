"""
Parameter sweep for v8's osmium settings on R1 data.

Uses a train/test split to avoid overfit:
  - TRAIN: days -2 and -1 (tune params)
  - TEST:  day 0           (report held-out PnL at best train config)

Varies:
  OSMIUM_EWMA_ALPHA    (how fast to track the local mean)
  OSMIUM_ANCHOR_WEIGHT (how much to pull toward 10000)
  OSMIUM_MAKE_EDGE     (passive quote spread half-width)
  OSMIUM_TAKE_EDGE     (aggressive mispricing threshold)
"""
import importlib.util
import warnings
import pandas as pd
from pathlib import Path
from itertools import product

warnings.filterwarnings("ignore")

from backtester import Backtester

DATA = Path("Data/ROUND_1")
LIMITS = {"INTARIAN_PEPPER_ROOT": 80, "ASH_COATED_OSMIUM": 80}

import submission as v8  # submission.py *is* v8

# Pre-load days
days = {}
for d in [-2, -1, 0]:
    p = pd.read_csv(DATA / f"prices_round_1_day_{d}.csv", sep=";")
    t = pd.read_csv(DATA / f"trades_round_1_day_{d}.csv", sep=";")
    days[d] = (p, t)


def make_trader(alpha, weight, make_edge, take_edge):
    class T(v8.Trader):
        pass
    # Module-level constants overridden at import — patch for this test run
    v8.OSMIUM_EWMA_ALPHA    = alpha
    v8.OSMIUM_ANCHOR_WEIGHT = weight
    v8.OSMIUM_MAKE_EDGE     = make_edge
    v8.OSMIUM_TAKE_EDGE     = take_edge
    return T


def evaluate(days_list, alpha, weight, make_edge, take_edge):
    Tcls = make_trader(alpha, weight, make_edge, take_edge)
    total = 0.0; pep = 0.0; osm = 0.0
    for d in days_list:
        p, t = days[d]
        bt = Backtester(p, t, trader=Tcls(), position_limits=LIMITS)
        bt.run(show_metrics=False, show_plot=False)
        m = bt.metrics()
        total += m["total_pnl"]
        pep += m["per_product"].get("INTARIAN_PEPPER_ROOT", {}).get("total_pnl", 0)
        osm += m["per_product"].get("ASH_COATED_OSMIUM",    {}).get("total_pnl", 0)
    return total, pep, osm


# ---- stage 1: EWMA alpha × anchor weight (edges fixed at 6/4) ----
print("=" * 80)
print("Stage 1: EWMA α × anchor_weight  (make_edge=6, take_edge=4)")
print("Evaluated on TRAIN = [-2, -1]")
print("=" * 80)
print(f"  {'α':>5s} {'anchor':>7s}  {'total':>9s} {'pepper':>9s} {'osmium':>9s}")
best_s1 = None
for alpha in [0.01, 0.02, 0.05, 0.10, 0.20, 0.40]:
    for weight in [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0]:
        tot, pep, osm = evaluate([-2, -1], alpha, weight, 6, 4)
        print(f"  {alpha:>5.2f} {weight:>7.2f}  {tot:>9.2f} {pep:>9.2f} {osm:>9.2f}")
        if best_s1 is None or osm > best_s1[2]:
            best_s1 = (alpha, weight, osm, tot)
print(f"\n  BEST α={best_s1[0]} w={best_s1[1]}  osm={best_s1[2]:.2f}  total={best_s1[3]:.2f}")

# ---- stage 2: make_edge × take_edge at best alpha/weight ----
print()
print("=" * 80)
print(f"Stage 2: make_edge × take_edge  (α={best_s1[0]}, w={best_s1[1]})")
print("Evaluated on TRAIN = [-2, -1]")
print("=" * 80)
print(f"  {'make':>4s} {'take':>4s}  {'total':>9s} {'pepper':>9s} {'osmium':>9s}")
best_s2 = None
for me in [4, 5, 6, 7, 8, 10, 12]:
    for te in [1, 2, 3, 4, 5, 6]:
        tot, pep, osm = evaluate([-2, -1], best_s1[0], best_s1[1], me, te)
        print(f"  {me:>4d} {te:>4d}  {tot:>9.2f} {pep:>9.2f} {osm:>9.2f}")
        if best_s2 is None or osm > best_s2[4]:
            best_s2 = (best_s1[0], best_s1[1], me, te, osm, tot)
print(f"\n  BEST  α={best_s2[0]} w={best_s2[1]}  make={best_s2[2]} take={best_s2[3]}  "
      f"osm={best_s2[4]:.2f}  total={best_s2[5]:.2f}")

# ---- stage 3: evaluate on held-out TEST = [0] ----
print()
print("=" * 80)
print("Stage 3: evaluate best-train config on held-out day 0")
print("=" * 80)
best = best_s2
tot_test, pep_test, osm_test = evaluate([0], best[0], best[1], best[2], best[3])
tot_all, pep_all, osm_all    = evaluate([-2, -1, 0], best[0], best[1], best[2], best[3])

print(f"  Config: α={best[0]} w={best[1]} make={best[2]} take={best[3]}")
print(f"  TEST day 0:   total={tot_test:>9.2f}  pepper={pep_test:>9.2f}  osmium={osm_test:>9.2f}")
print(f"  ALL 3 days:   total={tot_all:>9.2f}   pepper={pep_all:>9.2f}   osmium={osm_all:>9.2f}")

# For comparison, default v8 config
v8.OSMIUM_EWMA_ALPHA    = 0.05
v8.OSMIUM_ANCHOR_WEIGHT = 0.2
v8.OSMIUM_MAKE_EDGE     = 6
v8.OSMIUM_TAKE_EDGE     = 4
tot_def, pep_def, osm_def = evaluate([-2, -1, 0], 0.05, 0.2, 6, 4)
print(f"\n  (reference) default v8 ALL 3: total={tot_def:>9.2f}  osmium={osm_def:>9.2f}")
