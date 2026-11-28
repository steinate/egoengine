"""Audit saved inference requests without exposing evaluator state to the policy."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, required=True)
args = parser.parse_args()
root = args.root.resolve()
manifest = json.loads((root / "demonstration/manifest.json").read_text())
demo_paths = [str(root / "demonstration" / f["file"]) for f in manifest["frames"]]
reference_system = None
reference_tools = None
violations = []
runs = {}
first = {}
for run in sorted((root / "calls").glob("astra_ab_*")):
    calls = []
    for response_path in sorted(run.glob("*/response.json")):
        folder = response_path.parent
        audit = json.loads((folder / "request-audit.json").read_text())
        system = hashlib.sha256((folder / "instructions.txt").read_bytes()).hexdigest()
        if reference_system is None:
            reference_system, reference_tools = system, audit["tool_spec_sha256"]
        assert audit["condition"] in ("no_demo", "human_ego")
        if system != reference_system or audit["tool_spec_sha256"] != reference_tools:
            violations.append(f"{run.name}/{folder.name}: different system or action schema")
        if audit["model"] != "gpt-6-astra" or audit["reasoning_effort"] != "medium":
            violations.append(f"{run.name}/{folder.name}: different model or effort")
        images = audit["attached_images"]
        if audit["condition"] == "human_ego":
            if images[:len(demo_paths)] != demo_paths:
                violations.append(f"{run.name}/{folder.name}: missing or altered demonstration")
            observations = images[len(demo_paths):]
        else:
            observations = images
            if any(p in demo_paths for p in images):
                violations.append(f"{run.name}/{folder.name}: demonstration in baseline")
        if len(observations) not in (3, 6):
            violations.append(f"{run.name}/{folder.name}: observation image horizon mismatch")
        command = audit["command"]
        for flag in ["features.shell_tool=false", "features.multi_agent=false", "--ephemeral"]:
            if flag not in command:
                violations.append(f"{run.name}/{folder.name}: missing isolation option {flag}")
        prompt = (folder / "prompt.txt").read_text()
        for marker in ["evaluator-states.jsonl", "remaining_official_checks", "official_success_flags"]:
            if marker in prompt:
                violations.append(f"{run.name}/{folder.name}: evaluator-only marker in prompt")
        if folder.name == "000":
            first[run.name] = observations
        calls.append(int(folder.name))
    if calls and (len(calls) > 100 or calls != list(range(len(calls)))):
        violations.append(f"{run.name}: missing, repeated, or excess decisions")
    runs[run.name] = {"completed_calls": len(calls)}

pairs = []
for number in range(1, 6):
    a = first.get(f"astra_ab_20261118_p{number:02d}_no_demo")
    b = first.get(f"astra_ab_20261118_p{number:02d}_human_ego")
    if not a or not b:
        continue
    differences = []
    for left, right in zip(a, b):
        x, y = Image.open(left), Image.open(right)
        assert x.size == y.size == (640, 480)
        stats = ImageStat.Stat(ImageChops.difference(x, y))
        differences.append(sum(stats.mean)/3)
    pairs.append({"pair": number, "initial_camera_rgb_mae_0_to_255": differences,
                  "note": "Pixel differences recorded separately from exact physics reset pose matching."})

result = {"passed": not violations, "violations": violations, "runs": runs,
          "same_system_sha256": reference_system, "same_action_schema_sha256": reference_tools,
          "demo_frame_count": len(demo_paths), "initial_images": pairs,
          "scope": "Completed CLI calls only; complementary to source review and simulator reset audits."}
(root / "input-audit.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
if violations:
    raise SystemExit(1)
