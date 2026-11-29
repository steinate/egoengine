"""Render complete geometry-passing GrabNet/HOI clips into a new review folder.

No publishing to the approved gallery, and no substitution of old human clips.
The existing source-camera renderer is pinned and reused unchanged.
"""

import argparse
import hashlib
import html
import json
from pathlib import Path
import subprocess


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--ffmpeg", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--include-rejected",
        action="store_true",
        help="Render complete rejected candidates for explicit diagnostic review; never mark accepted",
    )
    a = p.parse_args()
    batch = a.batch.resolve()
    jobs = []
    for path in sorted((batch / "refined-motion").glob("*/verification.json")):
        qa = json.loads(path.read_text())
        if qa["status"] != "geometry_pass_visual_pending" and not (
            a.include_rejected and qa["status"] == "geometry_failed"
        ):
            continue
        folder = path.parent
        cfg = json.loads((folder / "config.json").read_text())
        if sha(folder / "worker.npz") != qa["worker_sha256"]:
            raise RuntimeError("Motion changed after verification")
        for view in ("ego", "front"):
            info = json.loads((folder / view / "input.json").read_text())
            if (
                info["worker_sha256"] != qa["worker_sha256"]
                or sha(info["worker"]) != qa["worker_sha256"]
            ):
                raise RuntimeError(
                    "Render motion differs from the verified native motion"
                )
        if not cfg.get("selected_grasps") or any(
            g.get("grasp_prior") != "official_GrabNet" for g in cfg["selected_grasps"]
        ):
            raise RuntimeError("Refusing to label an old geometric grasp as GrabNet")
        if (
            cfg.get("trajectory_backend")
            != "official_hoi_retarget_with_worker_constraints"
        ):
            raise RuntimeError("Unexpected trajectory backend")
        jobs.append(folder)
    if not jobs:
        raise RuntimeError("No complete geometry-passing GrabNet/HOI clips to render")
    renderer = a.run.resolve() / "a1-camera-release/render.py"
    if (
        sha(renderer)
        != "07d6a97b60132df640dd72c05fdaab846d95808e7f9023c5545659a84a1c6edb"
    ):
        raise RuntimeError("Source camera renderer changed; review before use")
    if (
        sha(renderer.with_name("worker_skin.py"))
        != "9ff975fd5f8da7d2c09530e47864ec33593e53059c532c432b262e9061c5f4e3"
    ):
        raise RuntimeError("Native skin renderer changed; review before use")
    a.output.mkdir(parents=True, exist_ok=False)
    receipts = []
    for folder in jobs:
        dirs = [folder / v for v in ("ego", "front")]
        log = a.output / (folder.name + ".log")
        with log.open("w") as f:
            subprocess.run(
                [
                    "bash",
                    str(a.run.resolve() / "run_env41.sh"),
                    str(renderer),
                    *map(str, dirs),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
        for d in dirs:
            record = json.loads((d / "render.json").read_text())
            info = json.loads((d / "input.json").read_text())
            if (
                record["output_sha256"] != sha(d / "pair.mp4")
                or record["frames"] != info["frames"]
            ):
                raise RuntimeError("Renderer did not produce a complete fresh clip")
            expected = [
                sha(Path(info["worker"])),
                sha(d / "extrinsics.npz"),
                sha(Path(info["stage"])),
                sha(Path(info["robot"])),
            ]
            if (
                record["inputs"] != expected
                or record["max_camera_matrix_error"] >= 1e-7
                or record["max_pts_error_s"] >= 0.001
            ):
                raise RuntimeError(
                    "Rendered inputs/calibration differ from requested inputs"
                )
        dest = a.output / (folder.name + ".mp4")
        subprocess.run(
            [
                str(a.ffmpeg),
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(dirs[0] / "pair.mp4"),
                "-i",
                str(dirs[1] / "pair.mp4"),
                "-filter_complex",
                "[0:v]split=2[a][b];[a]crop=640:360:0:0[r];[b]crop=640:360:640:0[e];[1:v]crop=640:360:640:0[f];[r][e][f]hstack=inputs=3[v]",
                "-map",
                "[v]",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            check=True,
        )
        probe = json.loads(
            subprocess.check_output(
                [
                    str(a.ffmpeg.with_name("ffprobe")),
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames,width,height",
                    "-of",
                    "json",
                    str(dest),
                ]
            )
        )["streams"][0]
        if int(probe["nb_frames"]) != info["frames"] or (
            probe["width"],
            probe["height"],
        ) != (1920, 360):
            raise RuntimeError("Triplet dimensions or frame count changed")
        receipts.append(
            dict(
                task=folder.name,
                file=dest.name,
                sha256=sha(dest),
                frames=info["frames"],
                visual_review="pending",
                geometry_status=json.loads((folder / "verification.json").read_text())[
                    "status"
                ],
                human_approved=False,
            )
        )
    (a.output / "manifest.json").write_text(json.dumps(receipts, indent=2))
    body = "".join(
        "<section><h2>"
        + html.escape(r["task"])
        + '</h2><p>机械臂　｜　官方机位 Human ego　｜　固定正面</p><video controls preload="metadata" src="'
        + html.escape(r["file"], quote=True)
        + '"></video></section>'
        for r in receipts
    )
    (a.output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>GrabNet / HOI 独立复核</title><style>body{font-family:sans-serif;max-width:1600px;margin:30px auto}video{width:100%}section{margin-bottom:40px}</style><h1>独立复核：待视觉检查</h1><p>几何检查通过不等于人工验收；原网页未覆盖。</p>'
        + body
    )
    print(a.output / "index.html")


if __name__ == "__main__":
    main()
