"""Collect per-job results without dropping failed jobs or including large assets."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--contacts", type=Path, required=True)
    p.add_argument(
        "--motion",
        type=Path,
        action="append",
        required=True,
        help="Later complete result directories take precedence",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(a.catalog, a.output / "catalog.json")
    rows = []
    for job in json.loads(a.catalog.read_text())["jobs"]:
        key = job["id"]
        assert Path(key).name == key and key not in (".", "..")
        candidates = [root / key for root in a.motion if (root / key).is_dir()]
        terminal = [
            d
            for d in candidates
            if (d / "verification.json").exists() or (d / "failure.json").exists()
        ]
        source = terminal[-1] if terminal else (candidates[-1] if candidates else None)
        dest = a.output / key
        dest.mkdir()
        row = dict(
            task=key,
            episode=job["episode"],
            frames=job["frames"],
            result_directory=str(source) if source else None,
            files={},
            status="motion_missing_or_pending",
            human_approved=False,
        )

        def copy_file(path, name):
            if path and path.is_file():
                shutil.copy2(path, dest / name)
                row["files"][name] = hashlib.sha256(
                    (dest / name).read_bytes()
                ).hexdigest()

        copy_file(a.contacts / key / "contacts.json", "contacts.json")
        if source:
            for name in [
                "config.json",
                "verification.json",
                "attempts.json",
                "failure.json",
                "worker.npz",
                "joint-parameters.npz",
            ]:
                copy_file(source / name, name)
            for view in ("ego", "front"):
                for name in ("render.json", "input.json", "extrinsics.npz"):
                    copy_file(source / view / name, view + "-" + name)
            if (source / "verification.json").exists():
                qa = json.loads((source / "verification.json").read_text())
                row["status"] = qa["status"]
                if "worker.npz" in row["files"]:
                    assert row["files"]["worker.npz"] == qa["worker_sha256"]
            elif (source / "failure.json").exists():
                row["status"] = "motion_failed"
                row["error"] = json.loads((source / "failure.json").read_text()).get(
                    "error"
                )
        rows.append(row)
    (a.output / "collection.json").write_text(
        json.dumps(
            dict(
                jobs=rows,
                count=len(rows),
                note="No videos or scene assets included. "
                "No automatic human approval. Exact Worker motion accompanies complete candidates.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
