"""
Side-by-side 3-day backtest of:
  1. Team's original 241251.py  (baseline before this work)
  2. submission.py              (our tuned v8 = greedy pepper + EWMA osmium)

Run:  python bench.py
"""
import importlib.util
import pandas as pd
from pathlib import Path
from backtester import Backtester

DATA = Path("Data/ROUND_1")
DAYS = [-2, -1, 0]
LIMITS = {"INTARIAN_PEPPER_ROOT": 80, "ASH_COATED_OSMIUM": 80}


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


team_mod = load_mod("/home/vectors/Downloads/241251/241251.py", "team_mod")
import submission as sub_mod


def run(name, Tcls):
    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)
    total = 0.0
    by = {"INTARIAN_PEPPER_ROOT": 0.0, "ASH_COATED_OSMIUM": 0.0}
    for d in DAYS:
        p = pd.read_csv(DATA / f"prices_round_1_day_{d}.csv", sep=";")
        t = pd.read_csv(DATA / f"trades_round_1_day_{d}.csv", sep=";")
        bt = Backtester(p, t, trader=Tcls(), position_limits=LIMITS)
        bt.run(show_metrics=False, show_plot=False)
        m = bt.metrics()
        ep = m["per_product"].get("INTARIAN_PEPPER_ROOT", {}).get("total_pnl", 0)
        op = m["per_product"].get("ASH_COATED_OSMIUM",    {}).get("total_pnl", 0)
        total += m["total_pnl"]
        by["INTARIAN_PEPPER_ROOT"] += ep
        by["ASH_COATED_OSMIUM"]    += op
        print(f"  day {d:>2d}  total={m['total_pnl']:>9.2f}  "
              f"| PEPPER={ep:>9.2f}  OSMIUM={op:>9.2f}")
    print(f"  3-DAY:  total={total:>9.2f}   "
          f"PEPPER={by['INTARIAN_PEPPER_ROOT']:>9.2f}   "
          f"OSMIUM={by['ASH_COATED_OSMIUM']:>9.2f}")
    return total, by


results = {}
for label, Tcls in [
    ("Team's 241251.py (baseline)",     team_mod.Trader),
    ("submission.py (v8 tuned)",        sub_mod.Trader),
]:
    results[label] = run(label, Tcls)


print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"  {'strategy':35s} {'total':>9s} {'pepper':>9s} {'osmium':>9s}")
for label, (tot, by) in results.items():
    print(f"  {label:35s} {tot:>9.2f} "
          f"{by['INTARIAN_PEPPER_ROOT']:>9.2f} {by['ASH_COATED_OSMIUM']:>9.2f}")

base_tot, base_by = next(iter(results.values()))
sub_tot, sub_by = list(results.values())[1]
print(f"\n  Δ vs baseline: total={sub_tot-base_tot:+9.2f} "
      f"({(sub_tot-base_tot)/base_tot*100:+.1f}%)   "
      f"pepper={sub_by['INTARIAN_PEPPER_ROOT']-base_by['INTARIAN_PEPPER_ROOT']:+9.2f}   "
      f"osmium={sub_by['ASH_COATED_OSMIUM']-base_by['ASH_COATED_OSMIUM']:+9.2f}")
