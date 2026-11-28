"""Build the offline reviewer and phase contact sheets from locally verified MP4s."""

from collect import DEST, OLD
import json, subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import io

MODES = {
    "press": "按合",
    "push": "平推",
    "rim": "捏边缘",
    "lift": "托起盖沿",
    "handle": "拉门",
    "hook": "钩住抽屉前缘",
    "turn": "捏住旋转",
    "food": "夹持食物",
    "fold": "折合箱盖",
}
items = []
summary = []
sheet = []
extra_path = DEST / "配对核验.json"
extra = json.loads(extra_path.read_text()) if extra_path.exists() else {}
for orig in json.load(open(OLD / "配对清单.json")):
    k = orig["variant"]
    d = DEST / "核验" / k
    if not (d / "choice.json").exists():
        continue

    def load(f):
        return json.load(open(d / f))

    hold = load("holdout.json")
    rh = load("render.json")
    ints = load("interaction.json")
    N = rh["frames"]
    v = "视频/" + k + ".mp4"
    item = dict(
        key=k,
        wrist=extra.get(k, {}).get("wrist", {}),
        name=orig["label"],
        video=v,
        old="../关节机构操作/" + orig["video"],
        episode=hold["source"].split(".")[0],
        oldEpisode=orig["episode"],
        frames=N,
        rows=ints,
        windows=load("windows.json"),
        hands=hold["hands"],
        mode=[MODES[a["mode"]] for a in ints],
    )
    previous = (
        load("previous-holdout.json")
        if (d / "previous-holdout.json").exists()
        else None
    )
    peak = max(x["peak_mm"] for x in hold["hands"].values())
    gate = min(x["directional_support_pct"] for x in ints)
    touch = min(x["exact_patch_contact_pct"] for x in ints)
    torque = next(
        (x.get("balanced_torque_pct") for x in ints if x["mode"] == "turn"), None
    )
    bad = peak > 5 or gate < 90 or touch < 90 or (torque is not None and torque < 90)
    item.update(
        peak=peak,
        force=gate,
        touch=touch,
        bad=bad,
        torque=torque,
        slip=load("slip.json") if (d / "slip.json").exists() else [],
    )
    before = max(r["peak_mm"] for r in previous["hands"].values()) if previous else None
    summary.append(
        dict(
            task=k,
            name=orig["label"],
            episode=item["episode"],
            frames=N,
            peak_mm=peak,
            old_peak_mm=before,
            min_patch_contact_pct=touch,
            min_directional_support_pct=gate,
            needs_review=bad,
            balanced_torque_pct=torque,
            initial_mm=max(x["initial_mm"] for x in hold["hands"].values()),
            render_matrix_error=rh["max_object_matrix_error"],
            stages=ints,
            slip=item["slip"],
            choice=load("choice.json")["variant"],
        )
    )
    # Capture the grasp or functional load in the hand itself, without baked tracking in the ego video.
    chosen = next((c for c in ints if c["mode"] == "food"), ints[0])
    t = (chosen["start"] + chosen["end_exclusive"]) // 2
    pic = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str(t / 30),
            "-i",
            str(DEST / v),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-",
        ]
    )
    im = Image.open(io.BytesIO(pic)).convert("RGB")
    x, y = item["windows"][chosen["side"]][t]
    hand = im.crop((x - 60, y - 60, x + 60, y + 60)).resize((180, 180))
    tile = Image.new("RGB", (326, 180), "#f7f7f5")
    tile.paste(im.resize((160, 90)), (0, 0))
    tile.paste(hand, (146, 0))
    dr = ImageDraw.Draw(tile)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", 14)
    except OSError:
        font = ImageFont.load_default()
    dr.text((4, 97), orig["label"][:11], font=font, fill="black")
    dr.text((4, 123), "帧 " + str(t), font=font, fill="black")
    sheet.append(tile)
    items.append(item)
if not items:
    raise SystemExit("no verified clips")
(DEST / "质量报告.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
out = Image.new("RGB", (326 * 3, 180 * ((len(sheet) + 2) // 3)), "white")
for i, p in enumerate(sheet):
    out.paste(p, (i % 3 * 326, i // 3 * 180))
out.save(DEST / "接触帧总览.jpg", quality=93)
template = Path(__file__).with_name("viewer.html").read_text()
(DEST / "手部交互审阅.html").write_text(
    template.replace(
        "GALLERY_DATA", json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    )
)
print(len(items), sum(s["needs_review"] for s in summary))
