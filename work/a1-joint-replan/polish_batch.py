from pathlib import Path
import sys, time, traceback
from joints import read
from polish import polish

run = Path(sys.argv[1])
sys.path.insert(0, str(run / "a1-hoi-quality"))
d = run / "a1-joint-replan"
stats = read(d / "humeral.json")
keys = [
    k
    for k, row in stats.items()
    if max(v["peak_deg"] for v in row["after"].values()) > 90
]
while keys:
    for k in keys.copy():
        f = d / "upperarm/final" / k / "verify.json"
        if not f.exists():
            continue
        try:
            polish(run, d, k)
        except Exception:
            traceback.print_exc()
        keys.remove(k)
    if keys:
        time.sleep(6)
