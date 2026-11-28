"""Sample one real contact frame per re-rendered task for internal visual review."""

from pathlib import Path
from PIL import Image, ImageDraw
import json, subprocess, io, sys
from concurrent.futures import ThreadPoolExecutor

root = Path.home() / "Documents/Codex/artifacts/a1-joint-replan"
base = root.parent / "a1-recorded-camera"
read = lambda p: json.loads(p.read_text())
views = read(base / "body-view.json")
rows = []
for m in read(base / "tasks.json"):
    k = m["key"]
    dr = root / "final" / k
    if not (dr / "verify.json").is_file():
        continue
    qa = read(dr / "verify.json")
    p = root / "review" / ("aligned" if views[k]["full_body"] else "tasks") / k
    if (
        qa["reasons"]
        or not (p / "render.json").exists()
        or read(p / "render.json")["inputs"][0] != qa["worker"]
    ):
        continue
    e = max(qa["contacts"], key=lambda x: x["end"] - x["begin"])
    frame = int((e["begin"] + e["end"]) // 2)
    rows.append((k, p / "pair.mp4", frame))


def grab(row):
    k, p, f = row
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            str(f / 30),
            "-i",
            str(p),
            "-vf",
            "crop=640:360:640:0,scale=210:118",
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-threads",
            "1",
            "pipe:1",
        ]
    )
    return k, Image.open(io.BytesIO(data)).convert("RGB")


out = Path(sys.argv[1])
out.mkdir(exist_ok=True, parents=True)
with ThreadPoolExecutor(4) as pool:
    tiles = list(pool.map(grab, rows))
for i in range(0, len(tiles), 20):
    part = tiles[i : i + 20]
    sheet = Image.new("RGB", (840, 141 * ((len(part) + 3) // 4)), (251, 251, 248))
    d = ImageDraw.Draw(sheet)
    for j, (k, im) in enumerate(part):
        x = 210 * (j % 4)
        y = 141 * (j // 4)
        sheet.paste(im, (x, y))
        d.text((x + 2, y + 120), k[:34], fill="black")
    sheet.save(out / ("sheet-" + str(i // 20) + ".jpg"), quality=88)
print(len(tiles), "contact frames")
