"""Release the four posture-corrected videos after verifying every embedded frame stream and IK checkpoint."""

from pathlib import Path
import hashlib, json, os, re, shutil, subprocess, sys, zipfile
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "a1-slim"))
from assemble import ART, PAGE, ARCHIVE, install, read, sha, write
from resolve import apply

base = ART / "a1-sort-contact"
store = ART / "a1-sort-posture"
out = store / "release"
keys = ["sort_the_rubbish_" + s for s in ("1l1r", "1l2r", "2l1r", "2l2r")]


def media(p):
    return {
        k: hashlib.sha256(v).digest()
        for k, v in re.findall(rb'id="media-([^"]+)">([^<]+)</script>', p.read_bytes())
    }


def main():
    if not out.exists():
        shutil.copytree(
            base / "release",
            out,
            copy_function=os.link,
            ignore=shutil.ignore_patterns("*.html"),
        )
    release = read(base / "release/release.json")
    hum = read(base / "release/humeral.json")
    prior_report = read(base / "release/sort-review.json")
    patches = {}
    reports = {}
    with zipfile.ZipFile(base / "worker-release.zip") as old:
        index = json.loads(old.read("index.json"))
        for k in keys:
            dr = store / "incoming" / k
            dst = out / "final" / k
            src = dr / "view"
            cfg = read(base / "release/final" / k / "config.json")
            view = cfg["views"]["tasks"]
            baseline = cfg["motion"]["sha256"]
            motion = sha(dr / "worker.npz")
            r = read(src / "render.json")
            m = read(src / "input.json")
            n = r["frames"]
            assert r["inputs"] == [
                motion,
                view["camera_sha256"],
                view["stage_sha256"],
                view["robot_sha256"],
            ]
            assert (
                sha(src / "extrinsics.npz") == view["camera_sha256"]
                and sha(src / "pair.mp4") == r["output_sha256"]
            )
            assert (
                n == view["frames"] == m["frames"]
                and r["max_camera_matrix_error"] < 1e-7
                and r["max_pts_error_s"] < 0.001
            )
            a = read(dr / "posture-check.json")
            c = read(dr / "garment-camera.json")
            axes = read(dr / "axes.json")
            ck = read(dr / "check.json")
            sh = read(dr / "shoulders.json")
            wr = read(dr / "wrist.json")
            assert n == c["frames"] == a["frames"] == r["external_surface"]["frames"]
            assert (
                r["guard_settings"] == m["worker_guard"]
                and abs(
                    r["external_surface"]["max_surface_offset_mm"]
                    - a["peak_skin_or_sleeve_offset_mm"]
                )
                < 0.1
            )
            assert (
                a["frames_intersecting_table"] == 0
                and a["table_min_mm"] > 0.35
                and a["peak_hand_offset_mm"] < 2
            )
            assert all(
                x["hand_in_view"] == x["forearm_in_view"] == 0 and x["frames"] > 0
                for x in a["idle"].values()
            )
            assert (
                c["frames_inside_either_garment"] == 0
                and a["closest_surface_in_view_mm"] > 35
            )
            assert (
                ck["limits_ok"]
                and ck["sha256"] == axes["worker"] == motion
                and max(v["max_excess_deg"] for v in axes["after"].values()) <= 0.1
            )
            assert max(v["peak_deg"] for v in sh.values()) <= 90.02 and all(
                v["world_step_deg"] < 7 and v["world_half_second_deg"] < 72
                for v in wr.values()
            )
            assert all(
                x["opposed_within_4p5mm"] >= x["frames"] * 0.95
                and x["max_distal_penetration_mm"] < 3.1
                and x["max_wrist_center_drift_mm"] < 0.01
                for x in a["grips"].values()
            )
            with old.open(k + "/pre-ik-worker.npz") as f:
                import io

                with np.load(io.BytesIO(f.read())) as seed, np.load(
                    dr / "worker.npz"
                ) as saved, np.load(dr / "ik-parameters.npz") as params:
                    rebuilt = apply(seed, params)
                    assert set(saved) == set(rebuilt) and all(
                        np.array_equal(rebuilt[n], saved[n]) for n in saved
                    )
            route = read(dr / "route.json")
            rec = read(dr / "recipe.json")
            assert rec["motion_sha256"] == motion
            data = read(dr / "fitted.json")
            assert data["sha256"] == sha(dr / "ik-parameters.npz")
            old_verify = read(base / "release/final" / k / "verify.json")
            report = dict(
                source_worker=baseline, worker=motion, posture=a, camera=c, route=route
            )
            mode = m.get("ego_mesh") or "source"
            assert r.get("ego_mesh") == m.get("ego_mesh") and r.get(
                "sleeve_start"
            ) == m.get("sleeve_start")
            length = "-" + str(m["sleeve_start"]) if mode == "both_sleeves" else ""
            silhouette = dr / ("silhouette-" + mode + length + ".json")
            skin = read(silhouette)
            assert (
                skin["missing_native_hand_faces"] == 0
                and skin["frames"] == n
                and skin["worst_disconnected_hand_pixels"] == 0
            )
            report["native_hand_silhouette"] = skin
            install(silhouette, dst / "hand-silhouette.json")
            patches[k + "/hand-silhouette.json"] = dst / "hand-silhouette.json"
            reports[k] = report
            patches[k + "/posture-seed.npz"] = base / "release/final" / k / "worker.npz"
            patches[k + "/posture-seed-config.json"] = (
                base / "release/final" / k / "config.json"
            )
            for name in (
                "worker.npz",
                "ik-parameters.npz",
                "fitted.json",
                "route.json",
                "recipe.json",
                "check.json",
                "axes.json",
                "shoulders.json",
                "wrist.json",
                "posture-check.json",
                "mesh-by-frame.npz",
                "garment-camera.json",
                "garment-by-frame.npz",
            ):
                install(dr / name, dst / name)
                patches[k + "/" + name] = dst / name
            for name in (
                "pair.mp4",
                "render.json",
                "input.json",
                "extrinsics.npz",
                "surface-by-frame.npz",
            ):
                install(src / name, out / "review/tasks" / k / name)
            patches[k + "/views/tasks/surface-by-frame.npz"] = (
                src / "surface-by-frame.npz"
            )
            hum[k]["after"] = sh
            release[k]["worker"] = motion
            record = dict(
                metric_revision=2,
                key=k,
                worker=motion,
                frames=n,
                world_wrist=wr,
                eye_shift_mm=float(np.linalg.norm(route["stance_offset_m"]) * 1000),
                posture=a,
                contact_p95_mm=max(v["hold_p95_mm"] for v in ck["landmarks"].values()),
                contact_peak_mm=max(v["hold_max_mm"] for v in ck["landmarks"].values()),
                contacts=a["grips"],
                reasons=release[k]["kinematic_reasons"],
                source_verify_worker=old_verify["worker"],
            )
            if k.endswith("2l2r"):
                identity = read(dr / "object-identity.json")
                assert identity["native_thumb_and_two_fingers_within_3p5mm"] == 216
                record["object_identity"] = identity
                for name in ("object-identity.json", "native.npz", "identity.npz"):
                    install(dr / name, dst / name)
                    patches[k + "/" + name] = dst / name
            write(dst / "verify.json", record)
            patches[k + "/verify.json"] = dst / "verify.json"
            view.update(input=m, video_sha256=r["output_sha256"])
            cfg["motion"]["sha256"] = motion
            for tag in cfg["checkpoints"]:
                tag["matches_release"] = False
            lineage = "a1-sort-posture/" + k
            cfg["checkpoints"].append(
                dict(
                    stage=lineage,
                    worker_sha256=motion,
                    matches_release=True,
                    method=rec["method"],
                )
            )
            cfg.update(
                selected_method=rec["method"],
                matched_motion_path=lineage,
                fitted_parameters=data,
                validation=release[k],
            )
            cfg["solver"].update(
                parameters=rec,
                method=rec["method"],
                selected_checkpoint=lineage,
                code_directory="code/a1-sort-posture",
                routing_seed="posture-seed.npz",
            )
            cfg["solver_evidence"]["previous_grasp_check_worker"] = baseline
            cfg["solver_evidence"]["posture"] = report
            write(dst / "config.json", cfg)
            patches[k + "/config.json"] = dst / "config.json"
            item = next(x for x in index["tasks"] if x["key"] == k)
            item.update(
                sha256=motion,
                wrist=wr,
                humeral=hum[k],
                contact_p95_mm=record["contact_p95_mm"],
                contact_peak_mm=record["contact_peak_mm"],
            )
            prior_report[k]["source_checkpoint"] = baseline
            prior_report[k]["latest_posture"] = report
        for name, v in [
            ("release.json", release),
            ("humeral.json", hum),
            ("posture-review.json", reports),
            ("sort-review.json", prior_report),
        ]:
            write(out / name, v)
            patches[name] = out / name
        for p in here.iterdir():
            if p.suffix in (".cpp", ".py") and p.name != "sites.py":
                patches["code/a1-sort-posture/" + p.name] = p
        patches["replay.py"] = here.parent / "a1-slim/replay.py"
        archive = store / "worker-release.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for e in old.infolist():
                if e.filename not in patches and e.filename != "index.json":
                    z.writestr(e, old.read(e))
            z.writestr("index.json", json.dumps(index, ensure_ascii=False))
            for name, p in patches.items():
                z.write(p, name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
    gen = here.parent / "a1-recorded-camera"
    env = dict(
        os.environ,
        A1_JOINT_ROOT=str(out),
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
        check=True,
        env=env,
    )
    page = out / "机械臂与人手对照.html"
    a, b = media(page), media(base / "release" / page.name)
    assert a.keys() == b.keys() and {k.decode() for k in a if a[k] != b[k]} == set(keys)
    subprocess.run(["node", gen / "check-viewer.cjs", page], check=True, env=env)
    if "--verify-only" in sys.argv:
        return
    install(page, PAGE)
    install(archive, ARCHIVE)
    for k in keys:
        install(
            out / "final" / k / "config.json",
            here.parent / "a1-slim/configs" / (k + ".json"),
        )
    write(
        ART / "a1-current-worker-release.json",
        dict(directory=str(out.relative_to(ART))),
    )


if __name__ == "__main__":
    main()
