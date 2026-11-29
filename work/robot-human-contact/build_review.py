"""Build an offline review page from explicit per-job results; never invent passes."""

import argparse, json, hashlib
from pathlib import Path


def build(manifest, output):
    data = json.loads(Path(manifest).read_text())
    assert data["tasks"], "No tasks"
    assert len({r["id"] for r in data["tasks"]}) == len(data["tasks"])
    root = Path(output).parent.resolve()
    for row in data["tasks"]:
        assert row["visual_status"] in ("pass", "fail", "pending", "motion_failed")
        for name in ([row["video"]] if row.get("video") else []) + list(
            row.get("files", {}).values()
        ):
            path = (root / name).resolve()
            assert path.is_relative_to(root) and path.is_file(), name
        if row.get("video"):
            assert (
                hashlib.sha256((root / row["video"]).read_bytes()).hexdigest()
                == row["video_sha256"]
            )
        if row["visual_status"] == "pass":
            assert row.get("video") and row.get("review_coverage")
    template = Path(__file__).with_name("review_template.html").read_text()
    encoded = (
        json.dumps(data, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    Path(output).write_text(template.replace("__REVIEW_DATA__", encoded))
    print(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    build(a.manifest, a.output)
