"""Stage-align reference and actual robot videos for evaluator-side inspection.

Neither stream is sped up. Each event's shorter stream holds its last frame.
Original complete robot videos are retained alongside this diagnostic montage.
"""
import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.audit.read_text())
    details = (report["status"].get("official_result") or {}).get("details", {})
    outcome = "PASS" if details and all(d.get("success") for d in details.values()) else "FAIL"
    dest = args.audit.parent / "stage-comparison"
    dest.mkdir(exist_ok=True)
    robot = next(p for p in report["videos"] if "cam_head" in p)
    fonts = [Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
             Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]
    font_path = next((str(p) for p in fonts if p.exists()), None)
    font = ImageFont.truetype(font_path, 22) if font_path else ImageFont.load_default()
    small = ImageFont.truetype(font_path, 18) if font_path else font
    commands, segments = [], []
    for item in report["events"]:
        if not item.get("robot_video_interval_s"):
            continue
        event = item["event"]
        start, end = item["robot_video_interval_s"]
        rs, re = event["reference_start_s"], event["reference_end_s"]
        duration = max(end-start, re-rs)
        stage = f"Event {event['event_id']} | size rank {event['object_rank_small_to_large']}/5 | {event['acting_hand']} hand"
        stage += " | TEMPORARY STAGING" if event["temporary_placement"] else " | final placement"
        banner = Image.new("RGB", (1280, 100), (22, 24, 29))
        draw = ImageDraw.Draw(banner)
        draw.text((12, 6), stage, font=font, fill="white")
        draw.text((12, 37), f"HUMAN REFERENCE | {rs:.2f}-{re:.2f}s", font=small, fill=(180, 220, 255))
        draw.text((652, 37), f"ASTRA ROBOT | {start:.2f}-{end:.2f}s | " + ("RGB check passed" if item["rgb_review_approved"] else "not completed"), font=small, fill=(255, 215, 160))
        draw.text((12, 69), f"Original speed; shorter side holds last frame. Diagnostic official result: {outcome}. Full uncut robot video supplied separately.", font=small, fill=(210, 210, 210))
        label = dest / f"event-{event['event_id']:02d}.png"
        banner.save(label)
        video = dest / f"event-{event['event_id']:02d}.mp4"
        graph = (f"[0:v]trim=start={rs}:end={re},setpts=PTS-STARTPTS,scale=640:480,setsar=1,fps=25,tpad=stop_mode=clone:stop_duration={duration-(re-rs):.3f}[ref];"
                 f"[1:v]trim=start={start}:end={end},setpts=PTS-STARTPTS,scale=640:480,setsar=1,fps=25,tpad=stop_mode=clone:stop_duration={duration-(end-start):.3f}[robot];"
                 "[ref][robot]hstack=inputs=2,pad=1280:580:0:100:black[body];[body][2:v]overlay=0:0[out]")
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(args.reference),
               "-i", robot, "-loop", "1", "-i", str(label), "-filter_complex", graph,
               "-map", "[out]", "-t", str(duration), "-an", "-c:v", "libx264", "-crf", "20",
               "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)]
        subprocess.run(cmd, check=True)
        commands.append(cmd)
        segments.append(video)
    listing = dest / "segments.txt"
    listing.write_text("".join(f"file '{p.name}'\n" for p in segments))
    final = dest.parent / "reference-vs-astra-by-stage.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
           "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(final)]
    subprocess.run(cmd, check=True)
    commands.append(cmd)
    (dest / "commands.json").write_text(json.dumps(commands, indent=2))
    print(final)


if __name__ == "__main__":
    main()
