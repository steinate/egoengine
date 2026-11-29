"""Reproducible visual contact sheets; never infer a pass from sampling alone."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--stride", type=int, default=15)
    a = p.parse_args()
    assert a.frames > 0 and a.stride > 0
    events = json.loads(a.events.read_text())["events"]
    selected = set(range(0, a.frames, a.stride)) | {a.frames - 1}
    for event in events:
        for frame in (event["contact_start"], event["end_exclusive"] - 1):
            selected.update(f for f in range(frame - 3, frame + 4) if 0 <= f < a.frames)
    selected = sorted(selected)
    a.output.mkdir(parents=True, exist_ok=True)
    # Decode once, rather than repeatedly seeking into compressed video.
    expression = "+".join(f"eq(n,{i})" for i in selected)
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run(
            [
                a.ffmpeg,
                "-v",
                "error",
                "-i",
                str(a.video),
                "-vf",
                f"select='{expression}'",
                "-fps_mode",
                "vfr",
                str(Path(scratch) / "%05d.png"),
            ],
            check=True,
        )
        frames = sorted(Path(scratch).glob("*.png"))
        assert len(frames) == len(selected), (len(frames), len(selected))
        for name, offset in [("ego", 640), ("front", 1280)]:
            for start in range(0, len(frames), 8):
                chunk = frames[start : start + 8]
                sheet = Image.new("RGB", (1280, ((len(chunk) + 1) // 2) * 386), "white")
                draw = ImageDraw.Draw(sheet)
                for j, path in enumerate(chunk):
                    with Image.open(path) as source:
                        assert source.size == (1920, 360)
                        crop = source.crop((offset, 0, offset + 640, 360))
                    x, y = j % 2 * 640, j // 2 * 386
                    sheet.paste(crop, (x, y + 26))
                    frame = selected[start + j]
                    draw.text(
                        (x + 8, y + 5),
                        f"{name} | frame {frame} | {frame/30:.3f} s",
                        fill="black",
                    )
                sheet.save(a.output / f"{name}-{start//8:02d}.jpg", quality=94)
    (a.output / "coverage.json").write_text(
        json.dumps(
            {
                "video": str(a.video.resolve()),
                "source_frames": a.frames,
                "sampled_frames": selected,
                "stride_frames": a.stride,
                "boundary_padding_frames": 3,
                "views": ["ego", "front"],
                "status": "visual_review_pending",
                "limitation": "Sampling is not an all-frame visual pass; use full-frame geometry reports and review suspicious intervals.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
