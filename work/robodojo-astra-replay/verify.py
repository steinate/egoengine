"""Compare the recorded and re-executed episode, independently of policy text."""
import argparse
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def states(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def controls(trace):
    return [(r["policy_step"], r["tool"], r["arguments"]) for r in trace["transcript"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    original, replay = args.source, args.replay
    source_trace = read(next((original / "traces").rglob("l4_inspect_transcript.json")))
    replay_trace = read(next((replay / "traces").rglob("l4_inspect_transcript.json")))
    expected, observed = controls(source_trace), controls(replay_trace)
    source_states = states(original / "evaluator-states.jsonl")
    replay_states = states(replay / "evaluator-states.jsonl")
    init_keys = ["objects", "joint_position", "ee_pose", "gripper_position", "steps", "step_limit"]
    first = [read(d / "initial-state.json") for d in (original, replay)]
    last = [read(d / "final-state.json") for d in (original, replay)]
    official_dir = Path((replay / "official-output-directory.txt").read_text())
    result = read(official_dir / "_result.json")
    pairs = list(zip(source_states, replay_states))
    equal_timeline = (len(source_states) == len(replay_states)
                      and all(a["steps"] == b["steps"] for a, b in pairs)
                      and last[0]["steps"] == last[1]["steps"])
    diffs = [math.dist(a["objects"][key][:3], b["objects"][key][:3])
             for a, b in pairs for key in a["objects"]]
    report = {
        "source_run_id": source_trace["run_id"], "replay_run_id": replay_trace["run_id"],
        "offline_model_calls": 0, "official_result": result,
        "initial_state_equal": {k: first[0][k] == first[1][k] for k in init_keys},
        "commands_equal": expected == observed, "source_command_count": len(expected),
        "replay_command_count": len(observed),
        "first_different_command_1based": next((i for i, (a, b) in enumerate(zip(expected, observed), 1)
                                                if a != b), None),
        "policy_observations_source_replay": [len(source_states), len(replay_states)],
        "control_step_timeline_equal": equal_timeline, "final_steps_source_replay": [s["steps"] for s in last],
        "max_position_error_m_at_matching_policy_boundaries": max(diffs) if diffs and equal_timeline else None,
        "final_object_position_delta_m": {k: math.dist(last[0]["objects"][k][:3], last[1]["objects"][k][:3])
                                          for k in last[0]["objects"]},
        "replay_termination_reason": replay_trace["termination_reason"],
        "replay_error": replay_trace["error_message"],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
