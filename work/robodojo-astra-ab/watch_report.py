"""Refresh the post-run report as scored episodes complete; never alter evaluation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
previous = None
while True:
    states = sorted(args.output.glob("astra_ab_*/status.json"))
    signature = tuple((str(p), p.stat().st_mtime_ns) for p in states)
    if signature != previous:
        subprocess.run([sys.executable, str(Path(__file__).with_name("summarize.py")),
                        "--output", str(args.output)], check=True)
        previous = signature
    if any(not json.loads(p.read_text())["valid"] for p in states):
        raise SystemExit("Infrastructure-invalid run found; matrix requires investigation")
    if len(states) == 10:
        break
    time.sleep(30)
