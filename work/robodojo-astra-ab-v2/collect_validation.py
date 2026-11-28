"""Collect one completed run and audit reference events against executed video frames.

Evaluator-side only: this script is never imported by the robot policy.
Copies small results/videos, not environment assets or authentication files.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess


def audit_events(plan, state, trace, fps=25):
    events = []
    for event in plan["events"]:
        record = {"event": event, "control_proposals": 0, "executed_actions": 0,
                  "planner_refusals": 0, "video_frame_start": None,
                  "video_frame_end_exclusive": None, "deviations": []}
        for turn in trace.get("turns", []):
            matching = []
            for call in turn.get("llm_calls", []):
                bridge = call.get("response", {}).get("bridge", {})
                action = bridge.get("event_bookkeeping") or {}
                if action.get("event_id") != event["event_id"] or bridge.get("origin") != "model":
                    continue
                record["control_proposals"] += 1
                record["planner_refusals"] += "planner status: Fail" in str(call.get("tool_result", ""))
                if action.get("deviation_reason"):
                    record["deviations"].append({"phase": action["phase"], "reason": action["deviation_reason"]})
                matching.append(call)
            execution = turn.get("execution") or {}
            if not matching or not execution.get("executed_waypoints", 0):
                continue
            # Only the final accepted action in a turn can have executed.
            last = turn.get("llm_calls", [])[-1]
            if last not in matching or last.get("tool") != "move_eef":
                continue
            record["executed_actions"] += 1
            head = execution.get("cameras", {}).get("head", {})
            start, end = head.get("start"), head.get("end")
            if start is not None and end is not None:
                record["video_frame_start"] = start if record["video_frame_start"] is None else min(start, record["video_frame_start"])
                record["video_frame_end_exclusive"] = end if record["video_frame_end_exclusive"] is None else max(end, record["video_frame_end_exclusive"])
        record["rgb_review_approved"] = event["event_id"] in state["completed_event_ids"]
        record["reviews"] = [r for r in state["verification_history"] if r["event_id"] == event["event_id"]]
        if record["video_frame_start"] is not None:
            record["robot_video_interval_s"] = [record["video_frame_start"]/fps, record["video_frame_end_exclusive"]/fps]
        events.append(record)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--remote-output", required=True)
    parser.add_argument("--host", default="root@123.57.187.96")
    parser.add_argument("--port", default="837")
    args = parser.parse_args()
    run = args.local_root / "runs" / args.run_id
    dest = args.local_root / "delivery" / args.run_id
    dest.mkdir(parents=True, exist_ok=True)

    def copy(source, name):
        target = dest / name
        temporary = target.with_suffix(target.suffix + ".part")
        subprocess.run(["scp", "-q", "-o", "ControlPath=none", "-P", args.port,
                        args.host + ":" + source, str(temporary)], check=True)
        temporary.replace(target)
        return target

    for name in ["status.json", "initial-state.json", "final-state.json", "evaluator-states.jsonl",
                 "run-manifest.json", "harness-progress.jsonl", "demo-plan.json"]:
        copy(args.remote_output + "/" + name, name)
    status = json.loads((dest / "status.json").read_text())
    copy(args.remote_output + f"/traces/{args.run_id}/layout-0/l4_inspect_transcript.json", "l4_inspect_transcript.json")
    # Ask the remote filesystem for video paths, without guessing success suffixes.
    code = "import pathlib,json; print(json.dumps([str(p) for p in pathlib.Path(" + repr(status["official_directory"]) + ").rglob('*.mp4')]))"
    import shlex
    output = subprocess.check_output(["ssh", "-o", "ControlPath=none", "-p", args.port, args.host,
                                      "python3 -c " + shlex.quote(code)], text=True)
    videos = [str(copy(p, Path(p).name)) for p in json.loads(output)]
    plan = json.loads((run / "plan.json").read_text())
    state = json.loads((run / "state.json").read_text())
    trace = json.loads((dest / "l4_inspect_transcript.json").read_text())
    calls = Counter(p.parent.name.split("_", 1)[1] for p in (run / "model-calls").glob("*/request.json"))
    report = {"status": status, "videos": videos, "model_calls_by_kind": dict(calls),
              "events": audit_events(plan, state, trace),
              "termination": {"reason": trace.get("termination_reason"),
                              "last_tool_arguments": (trace.get("transcript") or [{}])[-1].get("arguments"),
                              "hindsight": trace.get("hindsight")},
              "limitations": ["Independent RGB reviews are fallible; only official_result determines task success.",
                              "Robot and reference video timestamps are separate timelines, not frame-synchronized.",
                              "This diagnostic run is excluded from formal success-rate comparisons."]}
    (dest / "event-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    rows = ["# Harness v2 validation", "", "Unscored diagnostic; this is not an A/B success-rate result.", "",
            "Official result: `" + json.dumps(status["official_result"]) + "`", "",
            "Actual model calls: " + str(sum(calls.values())) + " " + str(dict(calls)), "",
            "| Event | Object rank | Hand | Temporary | Reference seconds | Robot video seconds | RGB review |", 
            "|---|---|---|---|---|---|---|"]
    for item in report["events"]:
        e = item["event"]
        interval = item.get("robot_video_interval_s")
        robot = "—" if interval is None else f"{interval[0]:.2f}–{interval[1]:.2f}"
        rows.append(f"| {e['event_id']} | {e['object_rank_small_to_large']} | {e['acting_hand']} | {e['temporary_placement']} | {e['reference_start_s']:.2f}–{e['reference_end_s']:.2f} | {robot} | {'approved' if item['rgb_review_approved'] else 'not approved'} |")
    rows += ["", "Termination: `" + json.dumps(report["termination"], ensure_ascii=False) + "`",
             "", *report["limitations"], "", *[f"[{Path(v).name}]({v})" for v in videos]]
    (dest / "report.md").write_text("\n".join(rows) + "\n")
    print(json.dumps({"delivery": str(dest), "video_count": len(videos), "model_calls": dict(calls)}))


if __name__ == "__main__":
    main()
