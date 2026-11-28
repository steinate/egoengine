"""Build and verify a frame-locked, offline comparison gallery in Downloads."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, shutil, subprocess, sys

HERE = Path(__file__).resolve().parent
BASE = Path.home() / "Downloads/InternData-A1-按发布任务配对/关节机构操作-动作连续性"
DEST = BASE / "三项真人动作与物理验证"
REMOTE = "/mnt/data/pengjiaqi/egoengine-workspace/run/a1-hoi-refinement/three-task"
CONFIG = {
    "drawer": (
        "drawer-rim",
        "rim/drawer",
        "pull_the_storagefurniture_left_arm_bottom",
        "episode_000000",
        "拉下层抽屉",
        "insert_remove_drawer-0",
        48,
    ),
    "knob": (
        "knob",
        "knob",
        "rotate_the_left_hearth_right_arm_clockwise",
        "episode_000000",
        "顺时针转旋钮",
        "screw_unscrew_fingers_fixture-1",
        160,
    ),
    "cup": (
        "cup-feedback",
        "feedback/cup",
        "hang_the_cup_on_rack_left_arm",
        "episode_000023",
        "拿杯上架",
        "insert_remove_cups_from_rack-0",
        62,
    ),
}


def shell(args):
    return subprocess.check_output([str(a) for a in args])


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pts(p):
    x = json.loads(
        shell(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                p,
            ]
        )
    )
    return [round(float(f["best_effort_timestamp_time"]), 5) for f in x["frames"]]


def f(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *[str(a) for a in args]], check=True)


def download(folder, filename, dest):
    addr = REMOTE + "/" + folder + "/" + filename
    expected = shell(["ssh", "ego-data", "sha256sum " + addr]).decode().split()[0]
    if not dest.is_file() or sha(dest) != expected:
        subprocess.run(["scp", "-q", "ego-data:" + addr, str(dest)], check=True)
    assert sha(dest) == expected


def build(t, root):
    folder, run, k, episode, title, ref, last = CONFIG[t]
    d = DEST / t
    d.mkdir(exist_ok=True, parents=True)
    for a, b in [
        ("render.json", "render.json"),
        ("fit.json", "fit.json"),
        ("ego.mp4", "after.mp4"),
    ]:
        download(folder, a, d / b)
    remotehash = (
        shell(["ssh", "ego-data", "sha256sum " + REMOTE + "/" + folder + "/worker.npz"])
        .decode()
        .split()[0]
    )
    meta = json.loads((d / "render.json").read_text())
    fit = json.loads((d / "fit.json").read_text())
    assert meta["worker_sha256"] == remotehash
    if t == "cup":
        parent = BASE.parent
        v = parent / "Human-ego" / (k + ".mp4")
        base = json.loads((parent / "核验" / (k + ".json")).read_text())
        old = base["render"]
        if not (d / "robot.mp4").is_file():
            subprocess.run(
                [
                    "scp",
                    "-q",
                    "ego-data:/mnt/data/pengjiaqi/egoengine-workspace/run/a1-five-replays/cup/release.mp4",
                    str(d / "robot.mp4"),
                ],
                check=True,
            )
        assert sha(d / "robot.mp4") == base["published_video_sha256"]
    else:
        v = BASE / "视频" / (k + ".mp4")
        old = json.loads((BASE / "核验" / k / "render.json").read_text())
        pair = BASE / "机器人对照素材/同机位重渲染" / (k + "-Eye.mp4")
        f(
            "-i",
            pair,
            "-vf",
            "crop=iw/2:ih:0:0",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            d / "robot.mp4",
        )
    if not (d / "before.mp4").is_file():
        shutil.copy2(v, d / "before.mp4")
    assert sha(v) == sha(d / "before.mp4") and meta["max_object_matrix_error"] == 0
    assert all(
        meta[q] == old[q]
        for q in [
            "source_trajectory_sha256",
            "source_stage_sha256",
            "frames",
            "ego_focal_mm",
            "fixed_eye",
        ]
    )
    assert {"time", "source_frame", "ego", "front", "world_transform"} <= set(
        fit["identical_arrays"]
    )
    timeline = pts(d / "before.mp4")
    n = len(timeline)
    assert (
        n == meta["frames"]
        and pts(d / "after.mp4") == timeline
        and pts(d / "robot.mp4") == timeline
    )
    f(
        "-i",
        d / "robot.mp4",
        "-i",
        d / "before.mp4",
        "-i",
        d / "after.mp4",
        "-filter_complex",
        "[0:v]scale=640:360,setsar=1[r];[r][1:v][2:v]hstack=3",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-g",
        "30",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        d / "compare.mp4",
    )
    assert pts(d / "compare.mp4") == timeline
    crop = {
        "drawer": "244:146:190:110",
        "knob": "244:146:200:148",
        "cup": "320:192:145:80",
    }[t]
    f(
        "-i",
        d / "before.mp4",
        "-i",
        d / "after.mp4",
        "-filter_complex",
        f"[0:v]crop={crop},scale=640:-2[a];[1:v]crop={crop},scale=640:-2[b];[a][b]hstack=2",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        d / "手型对照.mp4",
    )
    assert pts(d / "手型对照.mp4") == timeline
    for x in ["passive.json", "unpowered.mp4"]:
        shutil.copy2(root / run / x, d / x)
    assert pts(d / "unpowered.mp4") == timeline
    f(
        "-i",
        root / (ref + ".mp4"),
        "-vf",
        "select=between(n\\,"
        + str(fit["reference_frames"][0])
        + "\\,"
        + str(last)
        + "),setpts=PTS-STARTPTS,scale=640:-2",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        d / "真人参考.mp4",
    )
    audit = {
        "release_task": k,
        "episode": episode,
        "frames": n,
        "fps": 30,
        "render": meta,
        "baseline_render": old,
        "fit": fit,
        "pts_equal_all_four_movies": True,
        "rgba_source": "Isaac Sim 4.1",
        "offline_physics": "MuJoCo 3.2.7",
        "sha256": {p.name: sha(p) for p in d.glob("*.mp4")},
    }
    (d / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    trials = json.loads((d / "passive.json").read_text())
    nom = {
        r["variant"]: r
        for r in trials
        if r["scope"] == "full" and r["friction"] == 0.65
    }
    a = nom["after"]
    b = nom["before"]
    no = nom["no_hand"]
    sig = [r for r in trials if r["scope"] == "full" and r["variant"] == "after"]
    prefix = (
        "从原片第一帧开始，物体驱动关闭。用同一接触模型分别运行修正前、修正后和移除手。"
    )
    method = (
        prefix
        + " 每秒 360 个物理子步。手掌与指节采用蒙皮凸包和 1000 N/m 平移柔顺关节，未施加人体肌力上限。质量、摩擦和阻力为仿真假设。"
    )
    if t == "cup":
        unit = "mm"
        axis = "杯子相对初始帧的竖直位移（mm）"
        op = lambda x: [round((y[2] - x[0][2]) * 1000, 2) for y in x]
        curves = [op(s) for s in [a["target"], b["trace"], a["trace"], no["trace"]]]
        result = (
            "未拿稳。杯子离桌，随后从手里滑落。三栏视频仍按发布轨迹显示完整上架动作。"
        )
        stats = [
            ("原轨迹抬高", str(a["source_rise_mm"]) + " mm"),
            ("旧解抬高", str(b["object_rise_mm"]) + " mm"),
            ("新解抬高", str(a["object_rise_mm"]) + " mm"),
            ("移除手抬高", str(no["object_rise_mm"]) + " mm"),
        ]
        method += " 杯子为 100 g 的六自由度刚体，包含桌面和原杯架碰撞体。拿稳要求搬运段位置误差小于 25 mm、姿态误差小于 20° 且至少 95% 帧保持接触。另附从接触窗起点释放的结果。"
        marks = [("开始接触", 114), ("杯子抬升", 214), ("检查滑落", 245), ("松手", 329)]
        reference = "EgoDex 真人右手放杯入架，按左手镜像使用手指弯曲和腕部相对运动。视频为选取的动作片段。"
    else:
        unit = "mm" if t == "drawer" else "°"
        axis = "相对起始帧的" + ("拉出距离（mm）" if t == "drawer" else "旋转角度（°）")
        curves = [r for r in [a["target"], b["trace"], a["trace"], no["trace"]]]
        result = (
            "抽屉确实由手拉开，三档摩擦均通过位移检查。观察食指、中指越过前板上沿时，腕部与其余手指是否自然。"
            if t == "drawer"
            else "标准摩擦下旋钮沿正确方向转动，末角比原轨迹少约 6°。较低摩擦下转动不足。"
        )
        stats = [
            (label, str(val) + unit)
            for label, val in [
                ("原轨迹", a["requested"]),
                ("旧解末位移", b["achieved"]),
                ("新解末位移", a["achieved"]),
                ("移除手", no["achieved"]),
            ]
        ]
        threshold = "10 mm" if t == "drawer" else "8°"
        method += f" 被动滑轨或铰链仅有一个自由度，判定同时要求接触、终点误差和全程均方根误差均在相应标准内。两个误差上限均为 {threshold}。参考关节运动来自先前对该发布 episode 的重建。"
        marks = (
            [("预成形", 55), ("接触", 82), ("开始明显拉动", 145), ("拉开末帧", 213)]
            if t == "drawer"
            else [("预成形", 90), ("接触", 121), ("旋转中", 185), ("末帧", 218)]
        )
        reference = (
            "EgoDex 真人左手操作小抽屉，取手指预成形和钩拉时段。"
            if t == "drawer"
            else "EgoDex 真人右手拧固定件，取一次手指旋转的片段。参考物是螺纹件，幅度和方向由原灶台 episode 决定。"
        )
    sensitivity = (
        "摩擦系数 "
        + "、".join(
            f"{r['friction']} 时{'通过' if r['passed'] else '未通过'}"
            for r in sorted(sig, key=lambda r: r["friction"])
        )
        + f"。标准组模拟总法向接触力峰值为 {a['normal_force_peak_N']} N。"
    )
    scene = (
        f"{episode}　·　{n} 帧，30 fps　·　"
        + (
            "左栏为发布头部相机。"
            if t == "cup"
            else "左栏为原机械臂轨迹的同眼位重渲染。"
        )
        + " 新旧 Human ego 使用同一固定机位。"
    )
    return dict(
        key=t,
        name=title,
        scene=scene,
        result=result,
        stats=stats,
        axis=axis,
        curves=curves,
        frames=n,
        marks=marks,
        method=method,
        reference=reference + " 来源 " + ref + "。",
        sensitivity=sensitivity,
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        rows = list(pool.map(lambda t: build(t, Path(sys.argv[1])), CONFIG))
    page = (
        (HERE / "review.html")
        .read_text()
        .replace("/*DATA*/[]", json.dumps(rows, ensure_ascii=False))
    )
    p = DEST / "操作对照.html"
    p.write_text(page)
    original_index = BASE / "机器人对照素材/配对核验.json"
    if original_index.is_file():
        subprocess.run(
            [sys.executable, str(HERE.parent / "robot-review/sync_ego.py")], check=True
        )
