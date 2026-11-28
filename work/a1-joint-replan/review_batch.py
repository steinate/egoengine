"""Verify staged motion and render only accepted paired views."""

from pathlib import Path
import argparse, json, shutil, subprocess, time, traceback, sys


def read(p):
    return json.loads(p.read_text())


def verify_all(run, root, lane, lanes):
    from verify import run_check

    keys = sorted(
        p.parent.name for p in (run / "a1-recorded-camera/tasks").glob("*/input.json")
    )[lane::lanes]
    while keys:
        for k in keys.copy():
            dest = root / "final" / k
            if not (dest / "check.json").exists():
                continue
            try:
                if (
                    not (dest / "verify.json").exists()
                    or read(dest / "verify.json").get("metric_revision") != 2
                    or read(dest / "verify.json")["worker"]
                    != read(dest / "check.json")["sha256"]
                ):
                    run_check(run, root, k)
                keys.remove(k)
            except Exception:
                (dest / "verify-error.txt").write_text(traceback.format_exc())
                keys.remove(k)
        if keys:
            time.sleep(8)


def render_ready(run, root, lane=0, lanes=1):
    src = run / "a1-recorded-camera"
    views = read(src / "body-view.json")
    while True:
        pending = []
        for f in sorted((root / "final").glob("*/verify.json")):
            qa = read(f)
            k = qa["key"]
            if (
                qa.get("metric_revision") != 2
                or qa["reasons"]
                or sorted(views).index(k) % lanes != lane
            ):
                continue
            groups = ["aligned" if views[k]["full_body"] else "tasks"]
            if views[k]["full_body"] or views[k].get("eye_alternate"):
                groups.append("eyes")
            if views[k].get("eye_alternate"):
                groups.append("overview")
            for group in groups:
                dr = root / "review" / group / k
                dr.mkdir(parents=True, exist_ok=True)
                orig = src / group / k
                if (dr / "render.json").exists() and read(dr / "render.json")["inputs"][
                    0
                ] == qa["worker"]:
                    continue
                if (
                    (dr / "error.log").exists()
                    and (dr / "input.json").exists()
                    and read(dr / "input.json")["worker_sha256"] == qa["worker"]
                ):
                    continue
                m = read(orig / "input.json")
                m.update(
                    worker=str(f.with_name("worker.npz")), worker_sha256=qa["worker"]
                )
                (dr / "input.json").write_text(json.dumps(m, indent=1))
                shutil.copyfile(orig / "extrinsics.npz", dr / "extrinsics.npz")
                pending.append(str(dr))
        if pending:
            subprocess.run(
                ["bash", "run_env41.sh", str(src / "render.py"), *pending[:10]],
                cwd=run,
                check=True,
            )
        elif len(list((root / "final").glob("*/verify.json"))) == len(views):
            return
        else:
            time.sleep(8)


if __name__ == "__main__":
    mode, run, root, *args = sys.argv[1:]
    run = Path(run)
    root = Path(root)
    if mode == "verify":
        verify_all(run, root, *map(int, args))
    else:
        render_ready(run, root, *map(int, args))
