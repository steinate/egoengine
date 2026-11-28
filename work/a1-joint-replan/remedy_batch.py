"""Run the denser constrained IK on each failed case and promote only a verified pose."""

import json, sys, shutil, time, subprocess
from pathlib import Path
from joints import read, write


def promote(src, dst):
    for name in ("worker.npz", "check.json", "skin-check.json", "verify.json"):
        p = src / name
        if p.exists():
            tmp = dst / (name + ".incoming")
            shutil.copyfile(p, tmp)
            tmp.replace(dst / name)


def repair(run, root, lane, count):
    import traceback

    sys.path.insert(0, str(run / "a1-hoi-quality"))
    from refine import refine
    from verify import run_check
    from joints import Rig
    from quality import Human

    rig = Rig(run)
    subject = Human()
    keys = sorted(
        p.parent.name for p in (run / "a1-recorded-camera/tasks").glob("*/input.json")
    )[lane::count]
    while keys:
        for k in keys.copy():
            dst = root / "final" / k
            f = dst / "verify.json"
            if not f.exists() or read(f).get("metric_revision") != 2:
                continue
            keys.remove(k)
            if k.startswith("pour_redwine_"):
                v = root / "vessel/final" / k
                if not read(v / "verify.json")["reasons"]:
                    promote(v, dst)
                continue
            if not read(f)["reasons"]:
                continue
            try:
                refine(subject, rig, run, root, k, 530, True)
                tmp = root / "remedy"
                run_check(run, tmp, k)
                rr = read(tmp / "final" / k / "verify.json")
                if not rr["reasons"]:
                    promote(tmp / "final" / k, dst)
                    print("ACCEPT", k, flush=True)
            except Exception:
                print("ERROR", k, traceback.format_exc(), flush=True)
        if keys:
            time.sleep(8)


if __name__ == "__main__":
    repair(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
