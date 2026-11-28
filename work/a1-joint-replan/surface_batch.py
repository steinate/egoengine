from pathlib import Path
import sys, traceback, time
from joints import read, Rig
from remedy_batch import promote
from refine import refine
from verify import run_check

run = Path(sys.argv[1])
root = run / "a1-joint-replan"
sys.path.insert(0, str(run / "a1-hoi-quality"))
from quality import Human

rig = Rig(run)
subject = Human()
keys = sorted(p.parent.name for p in (root / "final").glob("*/check.json"))[
    int(sys.argv[2]) :: 3
]
for key in keys:
    original = root / "final" / key
    qa = read(original / "verify.json")
    if key == "heat_the_food_in_the_microwave":
        run_check(run, root, key)
        qa = read(original / "verify.json")
    if "contact gap" not in qa["reasons"]:
        continue
    try:
        refine(subject, rig, run, root, key, 450, True, True)
        candidate = root / "surface"
        run_check(run, candidate, key)
        dr = candidate / "final" / key
        if not read(dr / "verify.json")["reasons"]:
            promote(dr, original)
            print("ACCEPT", key, flush=True)
    except Exception:
        print("ERROR", key, traceback.format_exc(), flush=True)
