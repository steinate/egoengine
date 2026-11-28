"""Package all re-planned trajectories with their unchanged reference timing and quality measurements."""

from pathlib import Path
import argparse, hashlib, json, os, zipfile
from collections import Counter


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build(dst, src, recorded):
    release = read(src / "release.json")
    before = read(src / "before.json")
    shoulder = read(src / "humeral.json")
    names = before["joints"]
    caps = before["limits"]
    keys = sorted(before["tasks"])
    index = []
    old_bad = 0
    with zipfile.ZipFile(dst.with_suffix(".tmp"), "w", allowZip64=True) as z:
        z.write(src / "release.json", "release.json", zipfile.ZIP_DEFLATED)
        z.write(src / "visibility.json", "visibility.json", zipfile.ZIP_DEFLATED)
        z.write(src / "before.json", "before.json", zipfile.ZIP_DEFLATED)
        z.write(src / "humeral.json", "humeral.json", zipfile.ZIP_DEFLATED)
        for k in keys:
            f = src / "final" / k
            ck = read(f / "check.json")
            v = read(f / "verify.json")
            old = before["tasks"][k]
            m = read(recorded / "tasks" / k / "input.json")
            assert (
                ck["key"] == k
                and ck["limits_ok"]
                and ck["frames"] == old["frames"] == m["frames"]
            )
            assert (
                sha(f / "worker.npz") == ck["sha256"] == v["worker"]
                and ck["source_sha256"] == old["sha256"] == m["worker_sha256"]
                and v.get("metric_revision") == 2
            )
            bad = [
                name
                for name, row, cap in zip(names, old["scores"], caps)
                if any(x > y + 0.085 for x, y in zip(row, cap))
            ]
            old_bad += bool(bad)
            rot = shoulder[k]
            assert max(i["peak_deg"] for i in rot["after"].values()) <= 90.02
            aa = read(f / "axes.json")
            assert aa["worker"] == ck["sha256"] and all(
                z["max_excess_deg"] <= 0.1 for z in aa["after"].values()
            )
            rr = release[k]
            assert (
                rr["worker"] == ck["sha256"] and rr["kinematic_reasons"] == v["reasons"]
            )
            info = dict(
                humeral=rot,
                key=k,
                category=m["category"],
                frames=m["frames"],
                rerelease=rr["publish"],
                withheld=rr["kinematic_reasons"] + rr["visibility_reasons"] + rr.get("review_reasons", []),
                original_violations=bad,
                sha256=ck["sha256"],
                source_sha256=old["sha256"],
                wrist=v["world_wrist"],
                contact_p95_mm=v["contact_p95_mm"],
                contact_peak_mm=v["contact_peak_mm"],
                source_video=m["robot"],
                source_scene=m["stage"],
            )
            index.append(info)
            for name in (
                "worker.npz",
                "check.json",
                "verify.json",
                "axes.json",
                "skin-check.json",
                "side-validation.json",
                "table-validation.json",
                "asset-grip.json",
                "feature-check.json",
                "fold-visibility.npz",
                "fold-contact.json",
            ):
                p = f / name
                if p.exists():
                    if name == "axes.json":
                        assert read(p)["worker"] == ck["sha256"]
                    z.write(
                        p,
                        k + "/" + name,
                        (
                            zipfile.ZIP_STORED
                            if name.endswith(".npz")
                            else zipfile.ZIP_DEFLATED
                        ),
                    )
            z.write(recorded / "tasks" / k / "extrinsics.npz", k + "/timing-camera.npz")
        z.writestr(
            "index.json",
            json.dumps(
                dict(
                    tasks=index,
                    frames=sum(r["frames"] for r in index),
                    native_joints=names,
                    bounds=caps,
                    flagged_before=old_bad,
                ),
                ensure_ascii=False,
                indent=1,
            ),
            zipfile.ZIP_DEFLATED,
        )
        z.writestr(
            "说明.txt",
            "每项保留一个原始 episode。worker.npz 是 Worker 原骨架的逐帧局部变换，保留原文件的骨骼顺序、世界变换和 source_frame。timing-camera.npz 保存该 episode 的发布帧索引、时间戳、内参和头部相机外参。对象运动和机械臂录像沿用 index.json 中的源场景与录像。\ncheck.json 中每个节点按顺序记录相对绑定姿态的最大角度、每 1/30 秒最大转角和 0.5 秒最大转角（度）。verify.json 的 world_wrist 为手腕世界坐标系转角；contacts 的距离是已标记交互时段内，参与的手指末节皮肤到目标网格或布料材质点的最近距离。接触偏移按指垫原始位置统计。未通过独立检查的动作可在 index.json 的 withheld 中查到。关节和接触检查是运动学检查，不能替代关闭物体驱动的动力学实验。\n",
        )
    os.replace(dst.with_suffix(".tmp"), dst)
    print(
        len(index),
        "tasks",
        sum(not r["withheld"] for r in index),
        "qualified;",
        old_bad,
        "flagged before;",
        dst.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    home = Path.home()
    artifacts = home / "Documents/Codex/artifacts"
    pointer = artifacts / "a1-current-worker-release.json"
    current = artifacts / (read(pointer)["directory"] if pointer.exists() else "a1-joint-replan")
    parser.add_argument("--root", type=Path, default=current)
    parser.add_argument(
        "--recorded",
        type=Path,
        default=home / "Documents/Codex/artifacts/a1-recorded-camera",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=home / "Downloads/InternData-A1-90项Worker关节重规划.zip",
    )
    a = parser.parse_args()
    build(a.output, a.root, a.recorded)
