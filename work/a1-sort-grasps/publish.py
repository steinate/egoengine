"""Publish only the accepted Worker clips and retain the registered clips for pending reviews."""

from pathlib import Path
import os, sys, shutil, json, zipfile, subprocess

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "a1-slim"))
from assemble import ART, PAGE, ARCHIVE, read, write, sha, install

sys.path.insert(0, str(here.parent / "a1-microwave-family"))
from publish_family import streams

BASE = ART / "a1-rubbish-fixtures/release"
STORE = ART / "a1-sort-grasps"
OUT = STORE / "release"


def main():
    if not OUT.exists():
        shutil.copytree(
            BASE, OUT, copy_function=os.link, ignore=shutil.ignore_patterns("*.html")
        )
    rel, hum, vis = [
        read(BASE / n) for n in ("release.json", "humeral.json", "visibility.json")
    ]
    patches = {}
    changed = set()
    report = {}
    with zipfile.ZipFile(BASE.parent / "worker-release.zip") as z:
        index = json.loads(z.read("index.json"))
    for src in sorted((STORE / "final").glob("sort_the_rubbish*")):
        k = src.name
        cfg = read(BASE / "final" / k / "config.json")
        dest = OUT / "final" / k
        audit = read(src / "audit.json")
        clear = read(src / "clearance.json")
        vr = read(src / "verify.json")
        recipe = read(src / "recipe.json")
        reasons = list(vr["reasons"])
        assert sha(src / "worker.npz") == vr["worker"] == recipe["motion_sha256"]
        for key, row in clear["after"].items():
            if "table_depth_mm" in row and row["table_depth_mm"] > 3:
                reasons.append("table penetration")
            if any(x["peak_mm"] > 3 for x in row.values() if isinstance(x, dict)):
                reasons.append("shape penetration")
        normals = read(src / "opposition.json")
        recorded = read(src / "recorded-framing.json")
        if any(row["fraction"] < 0.95 for row in normals.values()):
            reasons.append("surface normal opposition")
        reasons = sorted(set(reasons))
        # Keep the camera failure visible on the task card when the original camera clips the carry.
        # In that case a corrected motion can replace the clip, but never count as fully reviewed.
        motion_pass = not (set(reasons) - {"contact framing"})
        if reasons == ["contact framing"] and not any(
            row["partially_outside_frames"] or row["fully_outside_frames"]
            for row in recorded.values()
        ):
            motion_pass = False
        window = recipe["events"]
        report[k] = dict(
            motion_metrics=read(src / "motion-metrics.json"),
            published=motion_pass,
            fully_reviewed=not reasons,
            reasons=reasons,
            normal_opposition=normals,
            recorded_camera=recorded,
            events=[
                dict(
                    object=e["object"],
                    asset=e["asset"],
                    side=e["side"],
                    start=e["start"],
                    end_exclusive=e["end_exclusive"],
                    shape=e["kind"],
                    metrics=audit[e["object"]],
                )
                for e in window
            ],
            clearance=clear,
            wrist=vr["world_wrist"],
        )
        qq = read(BASE / "final" / k / "verify.json")
        if motion_pass:
            ck = read(src / "check.json")
            view = cfg["views"]["tasks"]
            rv = STORE / "review/tasks" / k
            rr = read(rv / "render.json")
            motion = sha(src / "worker.npz")
            assert (
                motion == recipe["motion_sha256"] == vr["worker"] == ck["sha256"]
                and ck["limits_ok"]
            )
            assert rr["inputs"] == [
                motion,
                view["camera_sha256"],
                view["stage_sha256"],
                view["robot_sha256"],
            ]
            assert (
                rr["frames"] == view["frames"]
                and rr["max_pts_error_s"] < 0.001
                and rr["max_camera_matrix_error"] < 1e-7
            )
            assert rr["output_sha256"] == sha(rv / "pair.mp4") and view[
                "camera_sha256"
            ] == sha(rv / "extrinsics.npz")
            for n in (
                "worker.npz",
                "ik-parameters.npz",
                "check.json",
                "axes.json",
                "fitted.json",
                "shoulders.json",
                "recipe.json",
                "audit.json",
                "clearance.json",
                "opposition.json",
                "recorded-framing.json",
                "motion-metrics.json",
            ):
                install(src / n, dest / n)
                patches[k + "/" + n] = dest / n
            for n in ("input.json", "render.json", "extrinsics.npz", "pair.mp4"):
                install(rv / n, OUT / "review/tasks" / k / n)
            qq = vr
            cfg["motion"]["sha256"] = motion
            cfg["interaction_windows"] = [
                {a: e[a] for a in ("object", "side", "start", "end_exclusive")}
                for e in window
            ]
            lineage = "a1-sort-grasps/accepted/" + k
            for item in cfg["checkpoints"]:
                item["matches_release"] = False
            cfg["checkpoints"].append(
                dict(
                    stage=lineage,
                    worker_sha256=motion,
                    matches_release=True,
                    method=recipe["method"],
                )
            )
            cfg.update(
                fitted_parameters=read(src / "fitted.json"),
                matched_motion_path=lineage,
                selected_method=recipe["method"],
            )
            cfg["solver"] = dict(
                code_directory="code/a1-sort-grasps",
                parameters=recipe,
                method=recipe["method"],
                selected_checkpoint=lineage,
                exact_reconstruction="resolve.py",
                pre_ik_input="pre-ik-worker.npz",
                seed_archive="solver-seed.npz",
            )
            patches[k + "/solver-seed.npz"] = BASE / "final" / k / "worker.npz"
            raw=STORE / "pre-ik" / k / "worker.npz"
            assert sha(raw)==cfg["source_sha256"]
            patches[k + "/pre-ik-worker.npz"]=raw
            registered = read(rv / "input.json")
            registered["worker"] = str(
                Path(cfg["original_run"]) / lineage / "worker.npz"
            )
            write(OUT / "review/tasks" / k / "input.json", registered)
            view.update(input=registered, video_sha256=rr["output_sha256"])
            hum[k]["after"] = read(src / "shoulders.json")
            vis[k] = read(src / "visibility.json")
            rel[k].update(
                worker=motion,
                kinematic_reasons=[],
                visibility_reasons=[],
                review_reasons=[],
                publish=True,
                in_frame_fraction={
                    "tasks": sum(x["fraction"] for x in vis[k]["tasks"]) / len(window)
                },
            )
            if reasons:
                qq["reasons"] = []
                rel[k].update(visibility_reasons=["sort camera framing"], publish=False)
            bypath = {item["path"]: item for item in cfg["scene_inputs"]}
            for item in read(src / "source-files.json"):
                if item["path"] in bypath:
                    assert bypath[item["path"]]["sha256"] == item["sha256"]
                bypath[item["path"]] = item
            cfg["scene_inputs"] = list(bypath.values())
            changed.add(k)
        else:
            rel[k].update(review_reasons=["sort review pending"], publish=False)
            for n in (
                "worker.npz",
                "ik-parameters.npz",
                "fitted.json",
                "recipe.json",
                "audit.json",
                "clearance.json",
                "verify.json",
            ):
                patches[k + "/sort-trial/" + n] = src / n
        label = " · ".join(
            dict.fromkeys(
                {
                    "rounded": "近球形包覆",
                    "cylinder": "瓶身环握",
                    "irregular": "不规则表面对捏",
                }[e["kind"]]
                for e in window
            )
        )
        qq["sort_status"] = dict(
            published=motion_pass,
            bands=label,
            min_opposed_fraction=min(v["fraction"] for v in normals.values()),
            peak_target_depth_mm=max(
                v["peak_mm"]
                for key, row in clear["after"].items()
                if key not in ("L", "R")
                for v in row.values()
            ),
        )
        cfg["validation"] = rel[k]
        cfg.setdefault("solver_evidence", {})["sort_grasp_review"] = report[k]
        for n, data in [("verify.json", qq), ("config.json", cfg)]:
            write(dest / n, data)
            patches[k + "/" + n] = dest / n
        idx = next(row for row in index["tasks"] if row["key"] == k)
        idx.update(
            rerelease=rel[k]["publish"],
            sha256=rel[k]["worker"],
            withheld=rel[k]["kinematic_reasons"]
            + rel[k]["visibility_reasons"]
            + rel[k].get("review_reasons", []),
            humeral=hum[k],
            wrist=qq["world_wrist"],
            contact_p95_mm=qq["contact_p95_mm"],
            contact_peak_mm=qq["contact_peak_mm"],
        )
    assert len(report) == 4
    for n, data in [
        ("release.json", rel),
        ("humeral.json", hum),
        ("visibility.json", vis),
        ("sort-review.json", report),
    ]:
        write(OUT / n, data)
        patches[n] = OUT / n
    for p in list(here.glob("*.py")) + list(here.glob("*.sh")):
        patches["code/a1-sort-grasps/" + p.name] = p
    archive = STORE / "worker-release.zip"
    with zipfile.ZipFile(BASE.parent / "worker-release.zip") as src, zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED
    ) as dst:
        for ent in src.infolist():
            if ent.filename != "index.json" and ent.filename not in patches:
                dst.writestr(ent, src.read(ent))
        dst.writestr("index.json", json.dumps(index, ensure_ascii=False))
        for n, p in patches.items():
            dst.write(p, n)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(set(z.namelist())) == len(z.namelist())
    gen = here.parent / "a1-recorded-camera"
    env = dict(
        os.environ,
        A1_JOINT_ROOT=str(OUT),
        NODE_PATH=str(
            Path.home()
            / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
        ),
    )
    subprocess.run(
        [
            sys.executable,
            gen / "publish.py",
            "--joint-review",
            "--joint-staging",
            "--html-only",
        ],
        env=env,
        check=True,
    )
    page = OUT / "机械臂与人手对照.html"
    new, old = streams(page), streams(BASE / page.name)
    assert new.keys() == old.keys() and changed == {k for k in new if new[k] != old[k]}
    subprocess.run(["node", gen / "check-viewer.cjs", page], env=env, check=True)
    install(archive, ARCHIVE)
    install(page, PAGE)
    for k in report:
        install(
            OUT / "final" / k / "config.json",
            here.parent / "a1-slim/configs" / (k + ".json"),
        )
    write(
        ART / "a1-current-worker-release.json",
        dict(directory=str(OUT.relative_to(ART))),
    )
    print("Published", sorted(changed), "and verified", len(new), "streams", flush=True)


if __name__ == "__main__":
    main()
