"""Publish only the laptop correction, retaining earlier gallery cuts for comparison."""

import hashlib, json, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from build import DEST, MEDIA, SSH, capture, read, write_page, times

KEY = "open_the_laptop"
D = DEST / "打开笔记本-拇指拨盖"
REMOTE = "/mnt/data/pengjiaqi/egoengine-workspace/run/a1-hoi-refinement/" + KEY + "-"
SSH[SSH.index("ControlPath=/tmp/hoi-robot-compare-ssh")] = (
    "ControlPath=/tmp/hoi-thumb-v2-%C"
)


def fetch(version, name, local):
    path = REMOTE + version + "/" + name
    digest = capture("sha256sum " + path).split()[0].decode()
    if local.is_file() and hashlib.sha256(local.read_bytes()).hexdigest() == digest:
        return
    data = capture("cat " + path)
    assert hashlib.sha256(data).hexdigest() == digest
    local.write_bytes(data)


def main():
    D.mkdir(exist_ok=True)
    views = {
        "thumb-entry": "Human-ego",
        "thumb-entry-side": "固定侧视",
        "thumb-detail": "拇指侧近景",
    }

    def get_view(item):
        version, name = item
        fetch(version, "render.json", D / (name + ".json"))
        fetch(version, "ego.mp4", D / (name + ".mp4"))
        m = read(D / (name + ".json"))
        prev = read(DEST / "核验" / KEY / "render.json")
        assert (
            all(
                m[k] == prev[k]
                for k in ["source_trajectory_sha256", "source_stage_sha256", "frames"]
            )
            and m["max_object_matrix_error"] == 0
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(get_view, views.items()))
    for name in ["thumb-audit", "holdout", "interaction"]:
        fetch("thumb-entry", name + ".json", D / (name + ".json"))
    row = next(r for r in read(MEDIA / "配对核验.json") if r["key"] == KEY)
    lit = read(MEDIA / "同机位重渲染" / (KEY + ".json"))
    focus = read(MEDIA / "同机位重渲染" / (KEY + "-grip.json"))
    cuts = {
        **{k: row[k] for k in ["pair", "side"]},
        **{k: lit[k] for k in ["litPair", "litSide"]},
        "focusPair": focus["focusPair"],
    }
    pts = times(DEST / "视频" / (KEY + ".mp4"))
    overlay = {}
    for k, old in cuts.items():
        h = D / (("固定侧视" if k in ["side", "litSide"] else "Human-ego") + ".mp4")
        p = D / (k + ".mp4")
        assert times(h) == pts and times(DEST / old) == pts
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(DEST / old),
                "-i",
                str(h),
                "-filter_complex",
                "[0:v]crop=iw/2:ih:0:0[left];[left][1:v]hstack=2",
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
                str(p),
            ],
            check=True,
        )
        assert times(p) == pts
        overlay[k] = str(p.relative_to(DEST))
    audit = read(D / "thumb-audit.json")
    a = audit[KEY + "-thumb-entry"]
    old = audit[KEY + "-edgeaction"]
    q = read(D / "interaction.json")[0]
    depth = read(D / "holdout.json")
    overlay.update(
        lip=dict(
            thumb_leads=True,
            first_sustained_opposed_edge_frame=a["first_sustained_opposed_edge_frame"],
            first_one_degree_open_frame=a["first_one_degree_open_frame"],
        ),
        stats={k: [old["motion"][k], a["motion"][k]] for k in row["stats"]},
        peak_mm=max(v["peak_mm"] for v in depth["hands"].values()),
        contact_pct=q["exact_patch_contact_pct"],
        force_pct=q["directional_support_pct"],
        thumbDetail=str((D / "拇指侧近景.mp4").relative_to(DEST)),
    )
    assert times(D / "拇指侧近景.mp4") == pts
    (D / "配对更新.json").write_text(json.dumps(overlay, ensure_ascii=False, indent=2))
    write_page(read(MEDIA / "配对核验.json"))
    print("updated", len(pts), flush=True)


if __name__ == "__main__":
    main()
