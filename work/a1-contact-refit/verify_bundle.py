"""Verify every release entry against an installed Isaac workspace without rendering."""
import argparse
import json
import sys
from pathlib import Path

import replay_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--mount", action="append", default=[], metavar="FROM=TO")
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    rows = json.loads((bundle / "index.json").read_text())
    errors = {}
    for row in rows:
        key = row["key"]
        config = json.loads((bundle / "tasks" / key / "config.json").read_text())
        sys.argv = [str(bundle / "replay_release.py"), "--run-root", str(args.run_root),
                    "--task", key, "--check-only"]
        mounts = [*args.mount, config["original_run"] + "=" + str(args.run_root.resolve())]
        for mapping in args.mount:
            sys.argv.extend(["--mount", mapping])
        if row["updated"]:
            original = config["refit"]["baseline_worker"]
            for old, new in sorted((m.split("=", 1) for m in mounts),
                                   key=lambda pair: -len(pair[0])):
                if original.startswith(old.rstrip("/") + "/"):
                    original = new.rstrip("/") + original[len(old.rstrip("/")):]
                    break
            sys.argv.extend(["--verify-saved-ik", original])
        try:
            replay_release.main()
        except Exception as exc:
            errors[key] = str(exc)
    print(json.dumps({"verified": len(rows) - len(errors), "errors": errors}, ensure_ascii=False))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
