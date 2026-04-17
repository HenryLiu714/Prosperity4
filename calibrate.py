"""
Calibrate our backtester against the team's live submission (241251.log).

Live result on day 0 (1000-tick submission test): PEPPER +7286, OSMIUM +1723.

Run team's 241251.py Trader through our backtester on the SAME underlying data
(R1 day 0, truncated to the first 1000 ticks) and compare.

If the backtester's PnL matches live within ~20%, our projections are trustworthy.
"""
import importlib.util
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from backtester import Backtester

def load(p, n):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m

team = load("/home/vectors/Downloads/241251/241251.py", "team")

LIMITS = {"INTARIAN_PEPPER_ROOT": 80, "ASH_COATED_OSMIUM": 80}

# Option A: Use R1 day 0 data (but the live submission ran on a different slice)
# Option B: Use the activitiesLog-derived "prices_live.csv" (same slice the team ran on)

print("=" * 70)
print("A. Backtest team's 241251 on R1 day 0 full data (10k ticks)")
print("=" * 70)
p = pd.read_csv("Data/ROUND_1/prices_round_1_day_0.csv", sep=";")
t = pd.read_csv("Data/ROUND_1/trades_round_1_day_0.csv", sep=";")
bt = Backtester(p, t, trader=team.Trader(), position_limits=LIMITS)
bt.run(show_metrics=False, show_plot=False)
m = bt.metrics()
pep = m["per_product"]["INTARIAN_PEPPER_ROOT"]["total_pnl"]
osm = m["per_product"]["ASH_COATED_OSMIUM"]["total_pnl"]
print(f"  full-day PnL:    pepper={pep:.2f}   osmium={osm:.2f}   total={m['total_pnl']:.2f}")
print(f"  per 1000 ticks:  pepper≈{pep/10:.2f}   osmium≈{osm/10:.2f}")

print()
print("=" * 70)
print("B. Backtest team's 241251 on live submission data (1000 ticks)")
print("=" * 70)
p2 = pd.read_csv("Data/ROUND_1_LIVE/prices_live.csv", sep=";")
p2 = p2[p2["mid_price"] > 0]
t2 = pd.read_csv("Data/ROUND_1_LIVE/trades_live.csv", sep=";")
bt2 = Backtester(p2, t2, trader=team.Trader(), position_limits=LIMITS)
bt2.run(show_metrics=False, show_plot=False)
m2 = bt2.metrics()
pep2 = m2["per_product"].get("INTARIAN_PEPPER_ROOT", {}).get("total_pnl", 0)
osm2 = m2["per_product"].get("ASH_COATED_OSMIUM",    {}).get("total_pnl", 0)
print(f"  backtest PnL:    pepper={pep2:.2f}   osmium={osm2:.2f}   total={m2['total_pnl']:.2f}")

print()
print("=" * 70)
print("C. Compare to live-reported PnL (from activitiesLog's profit_and_loss)")
print("=" * 70)
# The activitiesLog includes profit_and_loss per tick.
pep_final = p2[p2["product"]=="INTARIAN_PEPPER_ROOT"].sort_values("timestamp").iloc[-1]
osm_final = p2[p2["product"]=="ASH_COATED_OSMIUM"   ].sort_values("timestamp").iloc[-1]
print(f"  LIVE final PnL:  pepper={pep_final['profit_and_loss']:.2f}   "
      f"osmium={osm_final['profit_and_loss']:.2f}   "
      f"total={pep_final['profit_and_loss']+osm_final['profit_and_loss']:.2f}")

print()
print("=" * 70)
print("CALIBRATION SUMMARY")
print("=" * 70)
print(f"  LIVE:        pepper={pep_final['profit_and_loss']:>8.0f}  osmium={osm_final['profit_and_loss']:>8.0f}")
print(f"  BT on LIVE:  pepper={pep2:>8.0f}  osmium={osm2:>8.0f}   "
      f"(ratio: pep={pep2/pep_final['profit_and_loss']:.2f}  "
      f"osm={osm2/osm_final['profit_and_loss']:.2f})")
print()
print("If BT/LIVE ratio ≈ 1, our backtester calibrates perfectly.")
print("If > 1, we overestimate (live will disappoint).")
print("If < 1, we underestimate (live will outperform backtest).")
