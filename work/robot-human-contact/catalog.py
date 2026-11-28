"""Create source-only jobs. Never imports previous human poses or hand recipes."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    rows = json.loads((a.run / "a1-grasp-audit-1126/batch.json").read_text())
    jobs = []
    for row in rows:
        src = row["config"]["views"][row["recorded_view"]]["input"]
        original = Path(src["original"]) if src.get("original") else None
        trajectory = original / "trajectory.npz" if original else None
        replay = original / "replay.usdc" if original else None
        fields = list(
            sorted(
                (a.run / "a1-hoi-quality" / row["key"] / "objects").glob("*/field.npz")
            )
        )
        missing = []
        for label, path in [("trajectory", trajectory), ("robot_replay", replay)]:
            if not path or not path.is_file():
                missing.append(label)
        if not fields:
            missing.append("object_surface_fields")
        # Only original robot/scene/calibration inputs cross this boundary.
        # Old IK recipes, human workers and manually chosen events are forbidden.
        jobs.append(
            dict(
                id=row["key"],
                episode=row["episode"],
                frames=row["frames"],
                trajectory=str(trajectory) if trajectory else None,
                robot_replay=str(replay) if replay else None,
                fields=[str(f) for f in fields],
                render_scene=src["stage"],
                layout=src.get("layout"),
                original=src.get("original"),
                robot_video=src["robot"],
                robot_video_info=src["video"],
                official_camera=str(
                    a.run
                    / "a1-camera-release/published"
                    / row["key"]
                    / row["recorded_view"]
                    / "extrinsics.npz"
                ),
                missing=missing,
            )
        )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(
        json.dumps(
            dict(
                schema=1,
                policy_sha256=hashlib.sha256(
                    Path(__file__).with_name("policy.json").read_bytes()
                ).hexdigest(),
                jobs=jobs,
            ),
            indent=2,
        )
    )
    print(
        json.dumps(
            dict(
                total=len(jobs),
                ready=sum(not j["missing"] for j in jobs),
                missing={
                    x: sum(x in j["missing"] for j in jobs)
                    for x in ["trajectory", "robot_replay", "object_surface_fields"]
                },
            )
        )
    )


if __name__ == "__main__":
    main()
