"""Export verified continuity videos beside the previous review, preserving both versions."""

from pathlib import Path
import hashlib, io, json, subprocess, sys, tarfile
from concurrent.futures import ThreadPoolExecutor
from collect import DEST as PREVIOUS, REMOTE, get

DEST = PREVIOUS.parent / "关节机构操作-动作连续性"
VIDEOS = DEST / "视频"
CHECK = DEST / "核验"
REVIEW = Path(__file__).with_name("motion_review.html")
KEYS = [r["task"] for r in json.loads((PREVIOUS / "质量报告.json").read_text())]
PICKS = {k: "continuous" for k in KEYS}
PICKS.update(
    open_the_laptop="edgeaction",
    open_the_trashcan="clear-motion",
    close_the_electriccooker="clear-motion",
    rotate_the_left_hearth_right_arm_clockwise="clear-motion",
    open_the_microwave_from_scratch="local-motion",
    heat_the_food_in_the_microwave="local-motion",
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def probe(p):
    a = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames,r_frame_rate,width,height",
                "-of",
                "json",
                str(p),
            ]
        )
    )["streams"][0]
    assert a["r_frame_rate"] == "30/1" and int(a["nb_read_frames"]) > 0
    return int(a["nb_read_frames"])


def transfer(item):
    k, v = item
    side = v == "edgeaction-side"
    name = k + "-" + v
    remote = REMOTE + "/" + name
    meta = CHECK / (name if side else k)
    mp = VIDEOS / (("打开笔记本-侧视" if side else k) + ".mp4")
    meta.mkdir(exist_ok=True, parents=True)
    receipt = meta / "下载核验.json"
    if receipt.exists() and mp.exists():
        cached = json.loads(receipt.read_text())
        if cached["variant"] == v and digest(mp) == cached["sha256"]:
            return True
    files = ["ego.mp4", "render.json", "retarget.json"]
    if not side:
        files += ["motion.json", "holdout.json", "interaction.json", "windows.json"]
    if v == "edgeaction":
        files += ["edge-check.json"]
    checks = " && ".join("test -s " + remote + "/" + f for f in files)
    ready = get(["sh", "-c", "'" + checks + " && echo yes || echo pending'"])
    if ready.strip() != b"yes":
        return False
    expected = get(["sha256sum", remote + "/ego.mp4"]).split()[0].decode()
    for i in range(5):
        try:
            content = get(["tar", "-C", remote, "-cf", "-", *files])
            with tarfile.open(fileobj=io.BytesIO(content)) as fs:
                buf = {f: fs.extractfile(f).read() for f in files}
            assert hashlib.sha256(buf["ego.mp4"]).hexdigest() == expected
            break
        except (tarfile.TarError, AssertionError, OSError):
            if i == 4:
                raise
    tmp = mp.with_suffix(".part.mp4")
    tmp.write_bytes(buf.pop("ego.mp4"))
    frames = probe(tmp)
    r = json.loads(buf["render.json"])
    assert r["frames"] == frames and r["max_object_matrix_error"] == 0
    if not side:
        old = json.load(open(PREVIOUS / "核验" / k / "render.json"))
        assert (
            r["source_trajectory_sha256"] == old["source_trajectory_sha256"]
            and r["source_stage_sha256"] == old["source_stage_sha256"]
            and frames == old["frames"]
        )
    for f, b in buf.items():
        (meta / f).write_bytes(b)
    tmp.replace(mp)
    receipt.write_text(
        json.dumps(dict(variant=v, sha256=expected, frames=frames), indent=2)
    )
    print("VERIFIED", name, frames, flush=True)
    return True


def comparison():
    k = "open_the_laptop"
    out = DEST / "打开笔记本-新旧与侧视.mp4"
    sources = [
        PREVIOUS / "视频" / (k + ".mp4"),
        VIDEOS / (k + ".mp4"),
        VIDEOS / "打开笔记本-侧视.mp4",
    ]
    if not all(p.is_file() for p in sources):
        return
    if out.is_file() and out.stat().st_mtime > max(p.stat().st_mtime for p in sources):
        return
    from PIL import Image, ImageDraw, ImageFont
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        bar = Image.new("RGB", (1920, 44), "#20252a")
        d = ImageDraw.Draw(bar)
        font = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", 23)
        for i, t in enumerate(
            ["上一版 · 第一人称", "新版 · 同一第一人称", "新版 · 固定侧视"]
        ):
            d.text((640 * i + 16, 6), t, font=font, fill="white")
        label = Path(scratch) / "header.png"
        bar.save(label)
        cmd = ["ffmpeg", "-y", "-v", "error"]
        for p in sources:
            cmd += ["-i", str(p)]
        cmd += [
            "-i",
            str(label),
            "-filter_complex",
            "[0:v][1:v][2:v]hstack=inputs=3,pad=1920:404:0:44[p];[p][3:v]overlay=0:0",
            "-an",
            "-frames:v",
            "310",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
        subprocess.run(cmd, check=True)
        assert probe(out) == 310


def review():
    summary = []
    previous = json.load(open(PREVIOUS / "质量报告.json"))
    for item in previous:
        k = item["task"]
        d = CHECK / k
        if not (d / "下载核验.json").exists():
            continue
        read = lambda n: json.load(open(d / n))
        motion = read("motion.json")
        ret = read("retarget.json")
        q = read("interaction.json")
        hs = read("holdout.json")["hands"]
        rec = read("下载核验.json")
        active = {c["side"][0].upper() for c in ret["contacts"]}

        def metric(t, n):
            return round(max(motion["hands"][s][t][n] for s in active), 2)

        stats = {
            n: [metric(t, n) for t in ["before", "after"]]
            for n in [
                "max_tip_step_mm",
                "wrist_step_deg",
                "peak_tip_acc_mm_frame2",
                "approach_tip_path_mm",
                "approach_tip_z_range_mm",
            ]
        }
        summary.append(
            dict(
                key=k,
                name=item["name"],
                episode=item["episode"],
                variant=rec["variant"],
                frames=rec["frames"],
                stats=stats,
                contacts=ret["contacts"],
                peak_mm=max(v["peak_mm"] for v in hs.values()),
                contact_pct=min(v["exact_patch_contact_pct"] for v in q),
                force_pct=min(v["directional_support_pct"] for v in q),
                torque=next(
                    (v.get("balanced_torque_pct") for v in q if v["mode"] == "turn"),
                    None,
                ),
                lip=read("edge-check.json") if k == "open_the_laptop" else None,
            )
        )
    (DEST / "逐任务运动与接触.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    if REVIEW.is_file():
        (DEST / "动作对照.html").write_text(
            REVIEW.read_text().replace(
                "TASK_DATA", json.dumps(summary, ensure_ascii=False)
            )
        )
    comparison()


if __name__ == "__main__":
    VIDEOS.mkdir(exist_ok=True, parents=True)
    tasks = list(PICKS.items()) + [("open_the_laptop", "edgeaction-side")]
    if "--laptop" in sys.argv:
        tasks = [x for x in tasks if x[0] == "open_the_laptop"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        ok = list(pool.map(transfer, tasks))
    review()
    print("READY", sum(ok), len(ok), flush=True)
