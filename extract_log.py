"""Extract the embedded activitiesLog + tradeHistory from the downloaded .log."""
import json
import re
import sys
from pathlib import Path

log_path = Path.home() / "Downloads/241251/241251.log"
out_dir = Path("Data/ROUND_1_LIVE")
out_dir.mkdir(parents=True, exist_ok=True)

with open(log_path) as f:
    obj = json.load(f)

print("keys:", list(obj.keys()))
if "submissionId" in obj:
    print("submissionId:", obj["submissionId"])

# activitiesLog looks like CSV text starting with "day;timestamp;product;..."
if "activitiesLog" in obj:
    (out_dir / "prices_live.csv").write_text(obj["activitiesLog"])
    n = obj["activitiesLog"].count("\n")
    print(f"  wrote prices_live.csv ({n} lines)")

# tradeHistory: could be CSV text or list of dicts
if "tradeHistory" in obj:
    th = obj["tradeHistory"]
    if isinstance(th, str):
        (out_dir / "trades_live.csv").write_text(th)
        n = th.count("\n")
        print(f"  wrote trades_live.csv ({n} lines)")
    elif isinstance(th, list):
        # JSON list of trade objects
        import csv
        if th:
            keys = list(th[0].keys())
            with open(out_dir / "trades_live.csv", "w", newline="") as cf:
                w = csv.DictWriter(cf, fieldnames=keys, delimiter=";")
                w.writeheader()
                w.writerows(th)
            print(f"  wrote trades_live.csv from JSON list ({len(th)} trades)")

# sandboxLog: trader print output, sometimes contains our own logs
if "sandboxLog" in obj:
    (out_dir / "sandbox.log").write_text(obj["sandboxLog"])
    print(f"  wrote sandbox.log ({len(obj['sandboxLog'])} bytes)")

print("\nPreview first 3 lines of prices_live.csv:")
lines = obj["activitiesLog"].splitlines()
for line in lines[:3]:
    print(" ", line)
print(f"  ... total lines: {len(lines)}")
