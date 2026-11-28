"""Add immediate-before and after arm stability comparisons to the local review."""

import json
import sys
from pathlib import Path
from build import DEST, MEDIA, capture, read, sha, times, write_page
from deliver_surface import TASKS, REMOTE, closeup
from sync_ego import make_pair, rel

OUT = DEST / "肘腕稳定性"
PREVIOUS = DEST / "门与盖片接触修正"


def fetch(remote, dest):
    digest = capture("sha256sum " + remote).decode().split()[0]
    if not dest.exists() or sha(dest) != digest:
        tmp = dest.with_suffix(".download")
        tmp.write_bytes(capture("cat " + remote))
        assert sha(tmp) == digest
        tmp.replace(dest)


def deliver(key, variant, front, probes):
    variant0, label, rect, guide = TASKS[key]
    folder = OUT / key
    folder.mkdir(parents=True, exist_ok=True)
    for v, file, name in [
        (variant, "ego.mp4", "ego.mp4"),
        (variant, "render.json", "render.json"),
        (variant, "stability.json", "stability.json"),
        (variant, "timeline-audit.json", "timeline-audit.json"),
        ("stable-front-before", "ego.mp4", "正面旧.mp4"),
        (front, "ego.mp4", "正面新.mp4"),
        ("stable-front-before", "render.json", "正面旧.json"),
        (front, "render.json", "正面新.json"),
    ]:
        fetch(f"{REMOTE}/{key}-{v}/{file}", folder / name)
    old = PREVIOUS / key
    new = folder / "ego.mp4"
    a, b = read(old / "render.json"), read(folder / "render.json")
    for r, body in [
        (read(folder / "正面旧.json"), a),
        (read(folder / "正面新.json"), b),
    ]:
        assert r["camera"] == "front" and r["worker_sha256"] == body["worker_sha256"]
    assert all(
        a[k] == b[k]
        for k in [
            "source_trajectory_sha256",
            "source_stage_sha256",
            "ego_focal_mm",
            "fixed_eye",
            "frames",
        ]
    )
    assert b["fixed_eye"] and b["max_object_matrix_error"] == 0
    pts = times(new)
    assert len(pts) == a["frames"]
    view = dict(
        egoPair=make_pair(folder / "第一人称稳定前后.mp4", old / "ego.mp4", new, pts),
        frontPair=make_pair(
            folder / "正面稳定前后.mp4",
            folder / "正面旧.mp4",
            folder / "正面新.mp4",
            pts,
        ),
        zoom=closeup(folder / "手型放大.mp4", old / "ego.mp4", new, pts, rect),
    )
    prior = read(PREVIOUS / "索引.json")[key]
    for prop, name in [
        ("pair", "机械臂头部"),
        ("litPair", "机械臂同机位"),
        ("focusPair", "夹爪"),
    ]:
        if prop in prior:
            view[prop] = make_pair(
                folder / (name + ".mp4"), DEST / prior[prop], new, pts, True
            )
    audit = read(folder / "stability.json")
    dyn = read(probes / key / "动力学.json")
    oldrows, newrows = audit["before"], audit["after"]
    sur = audit["surface_after"]
    labels = (
        ["首次", "重抓"]
        if key.endswith("scratch")
        else ["左手", "右手"] if key == "close_the_package" else ["作用段"]
    )
    metrics = []
    phys = []
    for l, x, y, trial in zip(labels, oldrows, newrows, dyn):
        n = next(
            r
            for r in trial["tests"]
            if r["variant"] == "after" and r["friction"] == 0.65
        )
        phys.append(f"{l} {n['achieved']:g}°，原轨迹 {n['requested']:g}°")
        metrics.append(
            [l + " · 肘部抖动", f"{x['elbow_acc']:.2f} → {y['elbow_acc']:.2f}"]
        )
    x, y = max(r["wrist_acc"] for r in oldrows), max(r["wrist_acc"] for r in newrows)
    metrics.append(["腕部抖动 · 各段最大 P95", f"{x:.2f} → {y:.2f}"])
    record = {
        "full_timeline": read(folder / "timeline-audit.json"),
        "joint_audit": audit,
        "isolated_hinge": dyn,
        "render": b,
    }
    (folder / "运动与无驱动核验.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2)
    )
    guide = "切到「正面看肘腕」以正常速度看肘部，再切回第一人称，以 0.5 倍速检查接触和松手。"
    contact = "、".join(
        f"{l} {r['all_three_pct']:g}%" for l, r in zip(labels, sur["rows"])
    )
    warning = (
        "独立无驱动铰链，" + "；".join(phys) + "。使用估计质量、阻力和手部碰撞代理。"
    )
    if "microwave" in key:
        warning += "微波炉的完整开门动作尚未通过独立物理验证。"
    if key == "close_the_package":
        guide += "原场景纸箱有一层 USD 引用缺失，两版沿用同一组可加载的盖片。"
    view["surfaceReview"] = dict(
        label=label,
        guide=guide,
        marks=prior["surfaceReview"]["marks"],
        metrics=metrics,
        method="数值为作用阶段逐帧位移二阶差分的第 95 百分位，单位 mm/帧²。肘取世界坐标，腕取活动物体坐标。",
        geometry="新版三指同时贴合率为" + contact + "，各指距目标表面阈值 3 mm。",
        warning=warning,
        results=rel(folder / "运动与无驱动核验.json"),
        detailLabel="查看逐阶段肘、腕、指根及物理试验数据",
    )
    (folder / "播放.json").write_text(json.dumps(view, ensure_ascii=False, indent=2))


def publish():
    items = {k: read(OUT / k / "播放.json") for k in TASKS}
    for key, view in items.items():
        full = read(OUT / key / "timeline-audit.json")
        arms = []
        for side, title in (("L", "左腕"), ("R", "右腕")):
            if "contact" in full["after"][side]:
                x = full["before"][side]["full"]["wrist"]
                y = full["after"][side]["full"]["wrist"]
                arms.append(f"{title} {x:.2f} → {y:.2f}")
        view["surfaceReview"]["geometry"] += (
            "按整段世界坐标计算的腕部 P95 为" + "、".join(arms) + " mm/帧²。"
        )
    p = OUT / "索引.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2))
    tmp.replace(p)
    write_page(read(MEDIA / "配对核验.json"))


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish()
    else:
        deliver(*sys.argv[1:4], Path(sys.argv[4]))
