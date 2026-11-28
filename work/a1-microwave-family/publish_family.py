"""Publish individually accepted Worker motions after all input and output hashes match."""

import hashlib, json, os, re, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "a1-slim"))
from assemble import ART, ARCHIVE, PAGE, read, write, install, sha

base = ART / "a1-microwave-20261124/release"
store = ART / "a1-microwave-family"
root = store / "release"
new = store / "new"


def camera_passes(view):
    return (
        view["target_any_visible_fraction"] >= 0.95
        and view["opposing_sites_framed_fraction"] >= 0.95
        and view["actual_contact_in_frame_fraction"] >= 0.95
        and view["invisible_during_contact"] == 0
        and view["max_held_sleeve_fraction"] < 0.35
        and view["worst_sleeve_over_door"] < 0.55
    )


def inputs(q, views):
    tests = {
        "接触时段": q["contact_fraction"] >= 0.95
        and q["longest_contact_gap_frames"] <= 4,
        "手与门几何穿入": max(
            q["peak_panel_or_rod_depth_mm"], q.get("handle_shell_depth_mm", 0)
        )
        <= 3,
        "肘腕姿态": q["elbow_lateral_min_cm"] >= 10
        and q["humeral_twist_deg"] <= 67
        and q["wrist_step_deg"] <= 5
        and q["wrist_half_second_deg"] <= 50
        and not q["bad_joints"]
        and q["axes_excess_deg"] <= 0.1,
        "操作机位": any(camera_passes(v) for v in views.values()),
    }
    return [s for s, v in tests.items() if not v]


def streams(page):
    return {
        name.decode(): hashlib.sha256(value).digest()
        for name, value in re.findall(
            rb'<script type="application/octet-stream" id="media-([^"]+)">([^<]*)</script>',
            page.read_bytes(),
        )
    }


def publish():
    if not root.exists():
        shutil.copytree(
            base, root, copy_function=os.link, ignore=shutil.ignore_patterns("*.html")
        )
    release = read(base / "release.json")
    human = read(base / "humeral.json")
    vis = read(base / "visibility.json")
    replacements = {}
    changed = set()
    audit = []
    keys = sorted(
        p.name
        for p in (new / "audit").iterdir()
        if (p / "before-contact.json").exists()
    )
    assert len(keys) == 17
    index_path = base.parent / "worker-release.zip"
    with zipfile.ZipFile(index_path) as z:
        index = json.loads(z.read("index.json"))
    for k in keys:
        dr = root / "final" / k
        before = base / "final" / k
        raw = new / "final" / k
        info = new / "audit" / k
        cfg = read(before / "config.json")

        def contact(tag):
            q = read(info / (tag + "-contact.json"))
            if q["kind"] == "handle":
                fp = info / (tag + "-handle-shell.npz")
                q["handle_shell_depth_mm"] = float(np.load(fp)["depth_m"].max() * 1000)
                replacements[k + "/door-audit/" + fp.name] = fp
            return q

        oldq = contact("before")
        oldv = {v: read(info / ("before-" + v + "-view.json")) for v in cfg["views"]}
        for v, w in oldv.items():
            w["actual_contact_in_frame_fraction"] = oldq["framed_contacts"][v]
        oldfail = inputs(oldq, oldv)
        tag = (
            read(raw / "recipe.json")["variant"]
            if (raw / "recipe.json").exists()
            else "before"
        )
        if tag == "before":
            current = oldq
            views = oldv
            failed = oldfail
            updated = False
        else:
            current = contact(tag)
            views = {
                v: read(info / ("after-" + v + "-view.json")) for v in cfg["views"]
            }
            for v, w in views.items():
                w["actual_contact_in_frame_fraction"] = current["framed_contacts"][v]
            failed = inputs(current, views)
            qa = read(raw / "verify.json")
            failed += qa["reasons"]
            updated = not failed
        qa = read((raw if updated else before) / "verify.json")
        r = release[k].copy()
        status = (
            "修正并通过" if updated else ("原动作通过" if not failed else "暂缓更新")
        )
        excluded = (
            [v for v, w in views.items() if not camera_passes(w)]
            if not failed
            else list(views)
        )
        evidence = dict(
            excluded_web_views=excluded,
            key=k,
            status=status,
            trial=tag,
            failed=failed,
            before=oldq,
            before_views=oldv,
            assessed=current,
            assessed_views=views,
        )
        evidence["criteria"] = dict(
            mesh_contact_distance_mm=4.5,
            site_radius_mm=17,
            penetration_limit_mm=3,
            minimum_grasp_fraction=0.95,
            longest_contact_gap_frames=4,
            minimum_elbow_offset_cm=10,
            humeral_twist_max_deg=67,
            wrist_max_deg_per_frame=5,
            wrist_max_deg_in_half_second=50,
            camera_margin_px=12,
            minimum_contact_framing_fraction=0.95,
            minimum_target_visible_fraction=0.95,
            maximum_sleeve_screen_fraction=0.35,
            maximum_sleeve_door_fraction=0.55,
        )
        ev_path = dr / "microwave-audit.json"
        write(ev_path, evidence)
        audit.append(evidence)
        replacements[k + "/microwave-audit.json"] = ev_path
        if updated:
            for name in [
                "worker.npz",
                "axes.json",
                "check.json",
                "shoulders.json",
                "ik-parameters.npz",
                "fitted.json",
                "recipe.json",
                "lineage.json",
            ]:
                install(raw / name, dr / name)
                replacements[k + "/" + name] = dr / name
            ck = read(dr / "check.json")
            digest = sha(dr / "worker.npz")
            assert digest == ck["sha256"] == qa["worker"] and ck["limits_ok"]
            assert all(
                v["max_excess_deg"] <= 0.1
                for v in read(dr / "axes.json")["after"].values()
            )
            human[k]["after"] = read(dr / "shoulders.json")
            cfg.update(
                matched_motion_path="a1-microwave-family/final/" + k,
                selected_method=ck["method"],
                fitted_parameters=read(dr / "fitted.json"),
            )
            for cp in cfg["checkpoints"]:
                cp["matches_release"] = False
            cfg["checkpoints"].append(
                dict(
                    stage=cfg["matched_motion_path"],
                    method=ck["method"],
                    worker_sha256=digest,
                    matches_release=True,
                )
            )
            cfg["motion"]["sha256"] = digest
            cfg["solver"].update(
                code_directory="code/a1-microwave-family",
                selected_checkpoint=cfg["matched_motion_path"],
                method=ck["method"],
                parameters=read(dr / "recipe.json"),
                seed_archive="solver-seed.npz",
            )
            cfg["solver"]["lineage"] = "lineage.json"
            cfg["solver"]["regenerate"] = [
                step["argv"] for step in read(dr / "lineage.json")["steps"]
            ]
            cfg["solver"]["intermediate_checks"] = {
                "each_step": ["inspect_hand.py", "<variant>", k],
                "handle_shell": (
                    ["handle_shell.py", k, "<variant>"]
                    if current["kind"] == "handle"
                    else []
                ),
            }
            cfg["solver"]["door_geometry"] = "door-model"
            replacements[k + "/solver-seed.npz"] = before / "worker.npz"
            for v, view in cfg["views"].items():
                src = new / "review" / v / k
                p = root / "review" / v / k
                rj = read(src / "render.json")
                m = read(src / "input.json")
                assert (
                    rj["inputs"]
                    == [
                        digest,
                        view["camera_sha256"],
                        view["stage_sha256"],
                        view["robot_sha256"],
                    ]
                    and rj["frames"] == ck["frames"]
                )
                assert (
                    rj["max_pts_error_s"] < 0.001
                    and rj["max_camera_matrix_error"] < 1e-7
                    and sha(src / "pair.mp4") == rj["output_sha256"]
                )
                for name in ["extrinsics.npz", "pair.mp4", "input.json", "render.json"]:
                    install(src / name, p / name)
                view.update(input=m, video_sha256=rj["output_sha256"])
                changed.add(k if v in ("tasks", "aligned") else k + "-" + v)
            r.update(
                worker=digest,
                kinematic_reasons=qa["reasons"],
                visibility_reasons=[],
                review_reasons=[],
                publish=True,
                in_frame_fraction={
                    v: float(x["target_in_frame_fraction"]) for v, x in views.items()
                },
            )
        elif failed:
            if tag != "before":
                for file in [
                    "worker.npz",
                    "ik-parameters.npz",
                    "fitted.json",
                    "verify.json",
                    "recipe.json",
                    "lineage.json",
                ]:
                    replacements[k + "/unreleased/" + file] = raw / file
                replacements[k + "/unreleased/solver-seed.npz"] = before / "worker.npz"
            r["publish"] = False
            r["review_reasons"] = ["microwave review pending"]
        if not updated:
            for name in [
                "worker.npz",
                "axes.json",
                "check.json",
                "shoulders.json",
                "ik-parameters.npz",
                "fitted.json",
            ]:
                if (before / name).is_file():
                    install(before / name, dr / name)
            for v in cfg["views"]:
                src = base / "review" / v / k
                dest = root / "review" / v / k
                for name in ["input.json", "render.json", "extrinsics.npz", "pair.mp4"]:
                    install(src / name, dest / name)
        vis[k]["door_review"] = views if updated else oldv
        release[k] = r
        for v, w in cfg["views"].items():
            w["microwave_review"] = {"shown_on_web": True, "view_passed": v not in excluded, "pose": status}
        cfg["validation"] = r
        cfg["solver_evidence"]["door_audit"] = evidence
        qa["door_audit"] = dict(
            status=status,
            geometry=current if updated else oldq,
            excluded_web_views=excluded,
        )
        for fp in (new / "profiles" / k).glob("*"):
            if fp.is_file():
                replacements[k + "/door-model/" + fp.name] = fp
        for v in views:
            for phase in ["before", "after"]:
                fp = info / (phase + "-" + v + "-visibility.npz")
                if fp.exists():
                    replacements[k + "/door-audit/" + fp.name] = fp
        for name, val in [("verify.json", qa), ("config.json", cfg)]:
            write(dr / name, val)
            replacements[k + "/" + name] = dr / name
        for name in ["before-geometry.npz", tag + "-geometry.npz"] + [
            ("after" if updated else "before") + "-" + v + "-visibility.npz"
            for v in views
        ]:
            p = info / name
            if p.exists():
                replacements[k + "/door-audit/" + name] = p
        record = next(x for x in index["tasks"] if x["key"] == k)
        record.update(
            humeral=human[k],
            rerelease=r["publish"],
            withheld=r["kinematic_reasons"]
            + r["visibility_reasons"]
            + r.get("review_reasons", []),
            sha256=r["worker"],
            wrist=qa["world_wrist"],
            contact_p95_mm=qa["contact_p95_mm"],
            contact_peak_mm=qa["contact_peak_mm"],
        )
    for name, val in [
        ("release.json", release),
        ("visibility.json", vis),
        ("humeral.json", human),
        ("microwave-family.json", audit),
    ]:
        write(root / name, val)
        replacements[name] = root / name
    for p in here.glob("*.py"):
        if p.name not in (
            "publish_family.py",
            "status.py",
            "continuous_grip.py",
            "elbow_clearance.py",
            "digit_clearance.py",
        ):
            replacements["code/a1-microwave-family/" + p.name] = p
    for p in here.glob("*.sh"):
        replacements["code/a1-microwave-family/" + p.name] = p
    archive = store / "worker-release.zip"
    with zipfile.ZipFile(index_path) as src, zipfile.ZipFile(
        archive, "w", compression=zipfile.ZIP_DEFLATED
    ) as dest:
        for ent in src.infolist():
            if ent.filename not in replacements and ent.filename != "index.json":
                dest.writestr(ent, src.read(ent))
        dest.writestr("index.json", json.dumps(index, ensure_ascii=False))
        for name, p in replacements.items():
            dest.write(p, name)
    with zipfile.ZipFile(archive) as z:
        assert (
            z.testzip() is None
            and len(z.namelist()) == len(set(z.namelist()))
            and len(
                [
                    p
                    for p in z.namelist()
                    if p.count("/") == 1 and p.endswith("/config.json")
                ]
            )
            == 90
        )
    generator = here.parent / "a1-recorded-camera"
    env = dict(
        os.environ,
        A1_JOINT_ROOT=str(root),
        NODE_PATH=str(
            Path.home()
            / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
        ),
    )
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
    old = streams(base / page.name)
    cur = streams(page)
    assert (
        cur.keys() == old.keys()
        and {k for k in cur if old[k] != cur[k]} == changed
    )
    subprocess.run(["node", generator / "check-viewer.cjs", page], env=env, check=True)
    install(archive, ARCHIVE)
    install(page, PAGE)
    for k in keys:
        install(
            root / "final" / k / "config.json",
            here.parent / "a1-slim/configs" / (k + ".json"),
        )
    write(
        ART / "a1-current-worker-release.json",
        dict(directory=str(root.relative_to(ART))),
    )
    print([(row["key"], row["status"], row["failed"]) for row in audit])


if __name__ == "__main__":
    publish()
