"""Report every catalog entry, including missing inputs and rejected candidates."""

import argparse, json
from collections import Counter
from pathlib import Path

p = argparse.ArgumentParser()
for name in ["catalog", "contacts", "grasps", "motion", "output"]:
    p.add_argument("--" + name, type=Path, required=True)
a = p.parse_args()
rows = []
for job in json.loads(a.catalog.read_text())["jobs"]:
    key = job["id"]
    row = dict(task=key, episode=job["episode"], missing=job.get("missing", []))

    def read(path):
        return json.loads(path.read_text()) if path.exists() else None

    contact = read(a.contacts / key / "contacts.json")
    failure = read(a.contacts / key / "failure.json")
    fits = [json.loads(f.read_text()) for f in (a.grasps / key).glob("grasp-??.json")]
    motion = read(a.motion / key / "config.json")
    mf = read(a.motion / key / "failure.json")
    verified = read(a.motion / key / "verification.json")
    row.update(
        contact_status=contact["status"] if contact else "extraction_failed_or_pending",
        contacts=len(contact.get("events", [])) if contact else 0,
        static_grasps=len(fits),
        static_pass=sum(f["qa"]["selected"]["passed"] for f in fits),
        status=(
            verified["status"]
            if verified
            else ("geometry_pending" if motion else "motion_failed_or_pending")
        ),
    )
    if row["missing"]:
        row["status"] = "missing_inputs"
    elif failure:
        row.update(status="extraction_failed", error=failure["error"])
    elif contact and not contact.get("events"):
        row["status"] = "no_supported_contacts"
    elif mf:
        row.update(status="motion_failed", error=mf["error"])
    if verified:
        row["metrics"] = {
            k: v
            for k, v in verified.items()
            if k.startswith("max_") or k == "crossing_frames"
        }
        row["failed_frame_rows"] = len(verified.get("failed_rows", []))
    row["visually_approved"] = False
    rows.append(row)
report = dict(
    total=len(rows),
    counts=dict(Counter(r["status"] for r in rows)),
    static_grasps=sum(r["static_grasps"] for r in rows),
    static_pass=sum(r["static_pass"] for r in rows),
    caveat="Static fits and successful process exits are not full-motion or visual approval.",
    tasks=rows,
)
a.output.write_text(json.dumps(report, indent=2))
print(json.dumps({k: v for k, v in report.items() if k != "tasks"}, indent=2))
