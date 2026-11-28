"""Only embed the exact encoded pair approved by the Worker interaction review."""

import hashlib
import json
import os
from pathlib import Path


def approved_pairs():
    default = Path(__file__).parent / "quality" / "release-manifest.json"
    path = Path(os.environ.get("A1_WORKER_RELEASE_MANIFEST", default))
    if not path.is_file():
        raise ValueError("缺少 Worker 验收清单，已停止生成发布页。")
    rows = json.loads(path.read_text())
    blocked = [
        r["key"]
        for r in rows
        if r.get("approved") is not True
        or not r.get("gates")
        or not all(x is True for x in r["gates"].values())
    ]
    if blocked or not rows:
        raise ValueError(f"本批 {len(blocked)} 项未通过验收，已停止生成发布页。")
    hashes = {r["key"]: r.get("reviewed_pair_sha256") for r in rows}
    if len(hashes) != len(rows) or any(
        not isinstance(v, str) or len(v) != 64 for v in hashes.values()
    ):
        raise ValueError("验收清单缺少唯一的已审录像校验值。")
    return hashes


def approved_video(row, approvals):
    data = Path(row["src"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != approvals.get(row["key"]):
        raise ValueError("所选录像与已审录像不一致：" + row["key"])
    return data
