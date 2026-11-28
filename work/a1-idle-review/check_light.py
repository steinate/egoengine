"""Compare background exposure against the same source stage/camera and reject incomplete RTX frames."""

from pathlib import Path
import argparse, hashlib, subprocess, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def brightness(video):
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            str(video),
            "-vf",
            "crop=640:360:640:0,scale=48:27",
            "-threads",
            "1",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
    )
    frames = np.frombuffer(data, "u1").reshape(-1, 27 * 48)
    return np.mean(frames, axis=1), np.quantile(frames, 0.85, axis=1)


def check(arguments):
    key, view, prior, now = arguments
    receipt = json.loads(now.with_name("render.json").read_text())
    expected = receipt["output_sha256"]
    out = now.with_name("exposure-check.json")
    if out.is_file() and json.loads(out.read_text()).get("video") == expected:
        return
    assert hashlib.sha256(now.read_bytes()).hexdigest() == expected
    a, p = brightness(prior)
    b, q = brightness(now)
    assert len(a) == len(b) == receipt["frames"]
    bad = np.flatnonzero(((q < p * 0.48) & (p > 56)) | ((b < 12) & (a > 46)))
    record = dict(
        key=key,
        view=view,
        video=expected,
        frames=len(b),
        dark_frames=int(len(bad)),
        first_dark_frames=bad[:15].tolist(),
        new_median=float(np.median(b)),
        source_median=float(np.median(a)),
    )
    out.write_text(json.dumps(record))
    if len(bad):
        print("EXPOSURE", key, view, record, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path)
    ap.add_argument("incoming", type=Path)
    args = ap.parse_args()
    jobs = [
        (
            p.parent.name,
            p.parent.parent.name,
            args.baseline / "review" / p.relative_to(args.incoming / "review"),
            p,
        )
        for p in sorted((args.incoming / "review").glob("*/*/pair.mp4"))
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(check, jobs))
    print("Verified exposure for", len(jobs), "videos")
