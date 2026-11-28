"""Rebuild the offline viewer and its matching replay bundle after validating each staged view."""

from pathlib import Path
import io, json, os, sys, zipfile, shutil, subprocess
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "a1-slim"))
from assemble import ART, PAGE, ARCHIVE, install, read, write, sha
from resolve import apply, array_sha

store = ART / "a1-idle-review"
base = ART / "a1-front-review"
old = base / "release"
out = store / "release"
incoming = store / "incoming"
gen = here.parent / "a1-recorded-camera"
code = ("render.py", "worker_skin.py", "guard.py", "front_skin.py")


def prepare():
    if not out.exists():
        shutil.copytree(old, out, copy_function=os.link, ignore=shutil.ignore_patterns("*.html"))
    subprocess.run([sys.executable, here / "check_light.py", old, incoming], check=True)
    rows = sorted(p.parent.name for p in (old / "final").glob("*/config.json"))
    assert len(rows) == 90
    release = read(old / "release.json")
    humeral = read(old / "humeral.json")
    patches = {"code/a1-idle-review/" + s.name: s for s in here.glob("*.py")}
    patches["replay.py"] = here.parent / "a1-slim/replay.py"
    counts = dict(tasks=0, single=0, dual=0, views=0, frame_hands=0, side_drops=[], frames=0)
    with zipfile.ZipFile(base / "worker-release.zip") as z:
        index = json.loads(z.read("index.json"))
        for k in rows:
            cfg = read(old / "final" / k / "config.json")
            src = incoming / "final" / k
            dst = out / "final" / k
            qa = read(src / "idle.json")
            phys = read(src / "physical.json")
            motion = sha(src / "worker.npz")
            assert qa["accepted"] and all(
                not any(v.get("unconfirmed_visibility", {}).values()) for v in qa["sides"].values()
            )
            counts["tasks"] += 1
            counts["frames"] += qa["frames"]
            counts["dual" if all(q["contacts"] for q in qa["sides"].values()) else "single"] += 1
            counts["frame_hands"] += sum(v["tested_frames"] for v in qa["sides"].values())
            for rec in phys["sides"].values():
                if "min_shoulder_to_wrist_drop_m" in rec:
                    counts["side_drops"].append(rec["min_shoulder_to_wrist_drop_m"])
            for v, view in cfg["views"].items():
                vv = incoming / "review" / v / k
                r = read(vv / "render.json")
                m = read(vv / "input.json")
                assert (
                    r["inputs"]
                    == [motion, view["camera_sha256"], view["stage_sha256"], view["robot_sha256"]]
                    and r["output_sha256"] == sha(vv / "pair.mp4")
                    and m["worker_sha256"] == motion
                    and r["frames"] == qa["frames"] == view["frames"]
                )
                assert (
                    sha(vv / "extrinsics.npz") == view["camera_sha256"]
                    and r["max_camera_matrix_error"] < 1e-7
                    and r["max_pts_error_s"] < 0.001
                )
                for field in ("original", "robot", "stage", "layout"):
                    assert m.get(field) == view["input"].get(field)
                if k.startswith("fold_"):
                    assert r.get("cloth_points_sha256")
                exposure = read(vv / "exposure-check.json")
                assert exposure["video"] == r["output_sha256"] and exposure["dark_frames"] == 0, (
                    k,
                    v,
                    exposure,
                )
                counts["views"] += 1
                view.update(
                    input=m,
                    video_sha256=r["output_sha256"],
                    renderer_sha256={f: sha(here / f) for f in code},
                )
                vp = out / "review" / v / k
                for name in ("render.json", "pair.mp4", "extrinsics.npz", "input.json"):
                    install(vv / name, vp / name)
                for name in ("render.json", "input.json"):
                    patches[k + "/views/" + v + "/" + name] = vp / name
                if v == "front":
                    ff = dict(view["framing"])
                    ff["camera_fit_source_worker"] = ff["worker_sha256"]
                    ff["rendered_worker_sha256"] = motion
                    view["framing"] = ff
                    write(vp / "framing.json", ff)
                    patches[k + "/views/front/framing.json"] = vp / "framing.json"
                    from importlib.util import spec_from_file_location, module_from_spec

                    spec = spec_from_file_location(
                        "video_check", here.parent / "a1-front-review/check_video.py"
                    )
                    mm = module_from_spec(spec)
                    spec.loader.exec_module(mm)
                    mm.check(vv)
                    install(vv / "video-check.json", vp / "video-check.json")
                    patches[k + "/views/front/video-check.json"] = vp / "video-check.json"
            prior = cfg["motion"]["sha256"]
            cfg["motion"]["sha256"] = motion
            assert sha(old / "final" / k / "worker.npz") == prior
            patches[k + "/idle-seed.npz"] = old / "final" / k / "worker.npz"
            patches[k + "/idle-seed-config.json"] = old / "final" / k / "config.json"
            assert phys["table_available"]
            for side in phys["sides"].values():
                assert not any(
                    side.get(phase, {}).get("new_intrusion_frames")
                    for phase in ("park", "transition")
                )
            assert max(x["world_step_deg"] for x in phys["wrist"].values()) <= 7.01
            assert max(x["world_half_second_deg"] for x in phys["wrist"].values()) <= 72.01
            if not all(q["contacts"] for q in qa["sides"].values()):
                unused = next(q for q in qa["sides"].values() if not q["contacts"])
                assert unused["tested_frames"] == qa["frames"] and unused["parked"] == [
                    [0, qa["frames"]]
                ]
            with (
                np.load(base / "seeds" / k / "pre-ik-worker.npz") as seed,
                np.load(src / "worker.npz") as solved,
            ):
                changed = np.flatnonzero((seed["local"] != solved["local"]).any(axis=(0, 2, 3)))
                data = dict(joint_indices=changed, fitted_transforms=solved["local"][:, changed])
                for name in solved:
                    if name != "local" and not np.array_equal(seed[name], solved[name]):
                        data["replace_" + name] = solved[name]
                cp = src / "ik-parameters.npz"
                np.savez_compressed(cp, **data)
                with np.load(cp) as pars:
                    back = apply(seed, pars)
                assert set(back) == set(solved) and all(
                    np.array_equal(back[n], solved[n]) for n in back
                )
                cfg["fitted_parameters"].update(
                    sha256=sha(cp),
                    native_joint_indices=changed.tolist(),
                    result_arrays={n: array_sha(a) for n, a in back.items()},
                )
            cfg["ik_reconstruction"]["coefficients_sha256"] = sha(cp)
            qa.update(
                previous_worker=prior,
                worker=motion,
                checked_cameras=[
                    v
                    for v, q in cfg["views"].items()
                    if v == "eyes" or (v == "tasks" and not q["input"].get("full_body"))
                ],
            )
            independent = read(store / "visibility-check.json")[k]
            assert all(
                q["new_frames_without_separating_plane"] == 0
                for camera in independent.values()
                for q in camera.values()
            )
            qa["camera_validation"] = independent
            cfg["idle_arm_solution"] = qa
            chosen = Path(cfg["views"][cfg["default_view"]]["input"]["worker"]).parent.relative_to(
                cfg["original_run"]
            )
            cfg["matched_motion_path"] = str(chosen)
            cfg["selected_method"] = "Contact-preserving Worker IK with body-side rest"
            cfg["solver"]["prior_checkpoint"] = cfg["solver"].get("selected_checkpoint")
            cfg["solver"]["selected_checkpoint"] = str(chosen)
            for item in cfg["checkpoints"]:
                item["matches_release"] = False
            cfg["checkpoints"].append(
                dict(
                    stage=str(chosen),
                    method="body-side rest between interactions",
                    worker_sha256=motion,
                    matches_release=True,
                )
            )
            cfg["solver"]["idle_arm_pass"] = dict(
                input_worker=prior,
                parameters="idle.json",
                frozen_result="worker.npz",
                contact_transforms_verified=True,
            )
            ck = read(old / "final" / k / "check.json")
            ck.update(
                sha256=motion,
                landmarks=phys["landmarks"],
                scores=phys["scores"],
                worst_frames=phys["worst_frames"],
                limits_ok=True,
                method="Native Worker IK with body-side rest",
            )
            vr = read(old / "final" / k / "verify.json")
            vr.update(
                worker=motion,
                world_wrist=phys["wrist"],
                humeral_peak_deg=max(a["peak_deg"] for a in phys["shoulders"].values()),
                idle_arm_pass=qa,
            )
            if "fold_visibility" in vr:
                vr["previous_fold_visibility"] = vr.pop("fold_visibility")
            if "posture" in vr:
                vr["previous_posture"] = vr.pop("posture")
            humeral[k]["after"] = phys["shoulders"]
            release[k]["worker"] = motion
            cfg["validation"] = release[k]
            for n, obj in [
                ("idle.json", qa),
                ("check.json", ck),
                ("verify.json", vr),
                ("config.json", cfg),
                ("physical.json", phys),
            ]:
                write(dst / n, obj)
            for n in ["axes.json", "worker.npz", "ik-parameters.npz"]:
                install(src / n, dst / n)
            for n in (
                "idle.json",
                "physical.json",
                "axes.json",
                "worker.npz",
                "ik-parameters.npz",
                "config.json",
                "check.json",
                "verify.json",
            ):
                patches[k + "/" + n] = dst / n
            item = next(i for i in index["tasks"] if i["key"] == k)
            item.update(
                front_video_sha256=cfg["views"]["front"]["video_sha256"],
                sha256=motion,
                wrist=phys["wrist"],
                humeral=humeral[k]["after"],
            )
            for field in ("sha256", "worker_sha256", "motion_sha256"):
                if item.get(field) == prior:
                    item[field] = motion
        write(out / "humeral.json", humeral)
        write(out / "release.json", release)
        write(store / "index.json", index)
        patches["index.json"] = store / "index.json"
        patches["release.json"] = out / "release.json"
        patches["humeral.json"] = out / "humeral.json"
        guide = store / "复现说明.txt"
        guide.write_text(
            "本版含 90 项任务的身体两侧待用手 IK、215 个相机视角的校验记录。每项的 idle.json 保存角色分工、接触和过渡时段、待用手姿态及第一人称可见性检查。physical.json 保存接触骨架核对后的手腕及桌沿测量。区间均从零开始且不含末端。idle-seed.npz 和 idle-seed-config.json 对应本轮修改前的动作和配置。用下方 resolve.py 命令以 pre-ik-worker.npz 与最新 ik-parameters.npz 精确恢复整段最终动作。回放使用随包 code/a1-idle-review 中的渲染器。\n\n"
            + z.read("复现说明.txt").decode()
        )
        patches["复现说明.txt"] = guide
        archive = store / "worker-release.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as new:
            for en in z.infolist():
                if en.filename not in patches:
                    new.writestr(en, z.read(en))
            for name, p in patches.items():
                new.write(p, name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
    env = dict(
        os.environ,
        A1_JOINT_ROOT=str(out),
        NODE_PATH=str(
            Path.home()
            / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules"
        ),
    )
    subprocess.run(
        [sys.executable, gen / "publish.py", "--joint-review", "--joint-staging", "--html-only"],
        check=True,
        env=env,
    )
    page = out / "机械臂与人手对照.html"
    for test in (gen / "check-viewer.cjs", here.parent / "a1-front-review/check-front.cjs"):
        subprocess.run(["node", test, page], check=True, env=env)
    assert counts["views"] == 215
    write(store / "summary.json", counts)
    install(archive, ARCHIVE)
    install(page, PAGE)
    for k in rows:
        install(out / "final" / k / "config.json", here.parent / "a1-slim/configs" / (k + ".json"))
    write(ART / "a1-current-worker-release.json", dict(directory=str(out.relative_to(ART))))
    print("Published", counts["tasks"], counts["views"], flush=True)


if __name__ == "__main__":
    prepare()
