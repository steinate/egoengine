"""Replace this task's two camera streams and configuration in the existing offline release."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "a1-slim"))
from assemble import ART, ARCHIVE, PAGE, read, sha, write, install

key = "open_the_microwave_from_scratch"
out = ART / "a1-microwave-20261124"
root = out / "release"
prev = ART / "a1-slim-20261124/release"
fresh = out / "new"
dr = root / "final" / key


def streams(page):
    return {
        name: hashlib.sha256(b).digest()
        for name, b in re.findall(
            rb'<script type="application/octet-stream" id="media-([^"]+)">([^<]*)</script>',
            page.read_bytes(),
        )
    }


def main():
    if not root.exists():
        shutil.copytree(
            prev, root, copy_function=os.link, ignore=shutil.ignore_patterns("*.html")
        )
    for f in fresh.rglob("*"):
        if f.is_file():
            install(f, root / f.relative_to(fresh))
    oldrow = read(prev / "release.json")[key]
    release = read(root / "release.json")
    hum = read(root / "humeral.json")
    ck = read(dr / "check.json")
    qa = read(dr / "verify.json")
    vis = read(dr / "after-view.json")
    bad = read(dr / "before-view.json")
    digest = sha(dr / "worker.npz")
    assert (
        ck["sha256"] == qa["worker"] == digest and ck["limits_ok"] and not qa["reasons"]
    )
    assert (
        bad["hand_or_door_invisible"] > 0
        and vis["frames"] == ck["frames"]
        and vis["hand_or_door_invisible"] == 0
        and vis["max_sleeve_over_door_fraction"] < 0.01
    )
    assert (
        max(x["max_excess_deg"] for x in read(dr / "axes.json")["after"].values())
        <= 0.1
    )
    assert read(dr / "shoulders.json")["R"]["peak_deg"] < 65
    qa["microwave_visibility"] = vis
    write(dr / "verify.json", qa)
    row = dict(oldrow, worker=digest, visibility_reasons=[], publish=True)
    release[key] = row
    assert (
        oldrow["visibility_reasons"] == ["sleeve occlusion"]
        and not oldrow["kinematic_reasons"]
    )
    write(root / "release.json", release)
    hum[key]["after"] = read(dr / "shoulders.json")
    write(root / "humeral.json", hum)
    visibility = read(prev / "visibility.json")
    visibility[key]["raster"] = vis
    write(root / "visibility.json", visibility)
    cfg = read(prev / "final" / key / "config.json")
    cfg["selected_method"] = ck["method"]
    cfg["matched_motion_path"] = "a1-microwave/final/" + key
    for item in cfg["checkpoints"]:
        item["matches_release"] = False
    cfg["checkpoints"].append(
        dict(
            stage=cfg["matched_motion_path"],
            method=ck["method"],
            worker_sha256=digest,
            matches_release=True,
        )
    )
    cfg["solver"].update(
        code_directory="code/a1-microwave",
        method=ck["method"],
        selected_checkpoint=cfg["matched_motion_path"],
        parameters=read(here / (key + ".json")),
        regenerate="From egoengine-workspace/run: bash a1-hoi-refinement/runtime.sh a1-microwave/solve.py <output-directory>",
    )
    cfg["motion"]["sha256"] = digest
    cfg["fitted_parameters"] = read(dr / "fitted.json")
    cfg["validation"] = row
    cfg["solver_evidence"].update(
        before=bad,
        after=vis,
        humeral=hum[key]["after"],
        wrist=qa["world_wrist"],
        held_landmark_p95_mm=qa["contact_p95_mm"],
    )
    for v, view in cfg["views"].items():
        p = root / "review" / v / key
        r = read(p / "render.json")
        m = read(p / "input.json")
        assert (
            r["inputs"]
            == [
                digest,
                view["camera_sha256"],
                view["stage_sha256"],
                view["robot_sha256"],
            ]
            and r["frames"] == ck["frames"]
        )
        assert (
            sha(p / "pair.mp4") == r["output_sha256"]
            and sha(p / "extrinsics.npz") == view["camera_sha256"]
        )
        view.update(input=m, video_sha256=r["output_sha256"])
    write(dr / "config.json", cfg)
    # Retain unmodified archive members and the seed used to rerun the task-specific solver.
    replacements = {
        key + "/" + n: dr / n
        for n in [
            "config.json",
            "axes.json",
            "check.json",
            "verify.json",
            "worker.npz",
            "ik-parameters.npz",
            "before-view.json",
            "after-view.json",
            "before-visibility.npz",
            "after-visibility.npz",
        ]
    }
    replacements[key + "/solver-seed.npz"] = prev / "final" / key / "worker.npz"
    replacements.update(
        {n: root / n for n in ["release.json", "visibility.json", "humeral.json"]}
    )
    for p in [
        "solve.py",
        "probe.py",
        "digits.py",
        "validate.py",
        "visibility.py",
        "freeze.py",
        key + ".json",
    ]:
        replacements["code/a1-microwave/" + p] = here / p
    for name in ["render.py", "worker_skin.py"]:
        replacements["code/a1-fold-release/" + name] = (
            here.parent / "a1-recorded-camera" / name
        )
    archive = out / "worker-release.zip"
    with zipfile.ZipFile(prev.parent / "worker-release.zip") as old, zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        index = json.loads(old.read("index.json"))
        record = next(r for r in index["tasks"] if r["key"] == key)
        record.update(
            humeral=hum[key],
            rerelease=True,
            withheld=[],
            sha256=digest,
            wrist=qa["world_wrist"],
            contact_p95_mm=qa["contact_p95_mm"],
            contact_peak_mm=qa["contact_peak_mm"],
        )
        for entry in old.infolist():
            if entry.filename not in replacements and entry.filename != "index.json":
                z.writestr(entry, old.read(entry))
        z.writestr("index.json", json.dumps(index, ensure_ascii=False))
        for name, p in replacements.items():
            z.write(p, name)
    with zipfile.ZipFile(archive) as z:
        assert (
            z.testzip() is None
            and len(
                [
                    p
                    for p in z.namelist()
                    if p.count("/") == 1 and p.endswith("/config.json")
                ]
            )
            == 90
            and len(z.namelist()) == len(set(z.namelist()))
        )
    env = dict(
        os.environ,
        A1_JOINT_ROOT=str(root),
        NODE_PATH=str(
            Path.home()
            / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
        ),
    )
    generator = here.parent / "a1-recorded-camera"
    subprocess.run(
        [
            sys.executable,
            generator / "publish.py",
            "--joint-review",
            "--joint-staging",
            "--html-only",
        ],
        env=env,
        check=True,
    )
    page = root / "机械臂与人手对照.html"
    original = streams(prev / "机械臂与人手对照.html")
    updated = streams(page)
    assert original.keys() == updated.keys() and {
        n.decode() for n in original if original[n] != updated[n]
    } == {key, key + "-detail"}
    subprocess.run(["node", generator / "check-viewer.cjs", page], env=env, check=True)
    install(archive, ARCHIVE)
    install(page, PAGE)
    install(dr / "config.json", here.parent / "a1-slim/configs" / (key + ".json"))
    write(
        ART / "a1-current-worker-release.json",
        dict(directory=str(root.relative_to(ART))),
    )


if __name__ == "__main__":
    main()
