"""Video-event planning, explicit execution tracking and independent RGB review."""
import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import uuid

from sequence import measured, next_step, update_feedback
from model_runner import BudgetExhausted, ModelRunner
from protocol import (ACTION_SCHEMA, EXECUTION_INSTRUCTIONS, PLAN_INSTRUCTIONS, PLAN_SCHEMA,
                      VERIFY_INSTRUCTIONS, VERIFY_SCHEMA, validate_action, validate_plan)


class Bridge:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "images").mkdir(exist_ok=True)
        self.lock = threading.Lock()

    def demo(self):
        manifest = json.loads((self.root / "demonstration/manifest.json").read_text())
        for frame in manifest["frames"]:
            path = self.root / "demonstration" / frame["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == frame["sha256"]
        return manifest

    def ref_images(self, ids, manifest):
        paths, labels = [], []
        for frame_id in sorted(set(ids)):
            frame = manifest["frames"][frame_id]
            paths.append(self.root / "demonstration" / frame["file"])
            labels.append(f"Attachment {len(paths)}: REFERENCE frame_id={frame_id}, t={frame['time_s']:.2f}s")
        return paths, labels

    def dialogue(self, messages, images):
        lines = []
        for index, message in enumerate(messages):
            copy = json.loads(json.dumps(message))
            if isinstance(copy.get("content"), list):
                for part in copy["content"]:
                    if part.get("type") != "image_url":
                        continue
                    uri = part["image_url"]["url"]
                    assert uri.startswith("data:image/")
                    data = base64.b64decode(uri.split(",", 1)[1], validate=True)
                    suffix = ".png" if uri.startswith("data:image/png") else ".jpg"
                    path = self.root / "images" / (hashlib.sha256(data).hexdigest() + suffix)
                    if not path.exists():
                        path.write_bytes(data)
                    images.append(path)
                    part.clear()
                    part.update(type="text", text=f"[Attachment {len(images)}: ROBOT observation, message {index}; camera identified by adjacent text]")
            lines.append(json.dumps(copy, ensure_ascii=False))
        return "\n".join(lines)

    @staticmethod
    def observations(messages):
        return [m for m in messages if isinstance(m.get("content"), list) and
                any(p.get("type") == "image_url" for p in m["content"])]

    def plan(self, runner, messages, condition, manifest):
        has_demo = condition == "human_ego"
        ids = range(len(manifest["frames"])) if has_demo else []
        images, labels = self.ref_images(ids, manifest)
        goal = messages[1]
        initial = self.observations(messages)[-1]
        prompt = "TASK AND INITIAL ROBOT OBSERVATION:\n" + self.dialogue([goal, initial], images)
        prompt += "\nROBOT EMBODIMENT CONTEXT (feasibility context; do not rewrite the demonstrated chronology):\n" + messages[0]["content"]
        prompt += "\nREFERENCE VIDEO FRAME MAPPING (none in baseline):\n" + "\n".join(labels)
        prompt += "\nSelect at most 8 evidence frame IDs per event, including grasp and release. Describe observed intermediate stages explicitly."
        result, audit = runner.invoke("plan", PLAN_INSTRUCTIONS, prompt, images, PLAN_SCHEMA)
        errors = validate_plan(result, len(manifest["frames"]), has_demo)
        return result, audit, errors

    def verify(self, runner, state, messages, manifest):
        event = state["plan"]["events"][state["active_index"]]
        images, labels = self.ref_images(event["reference_frame_ids"], manifest)
        latest = self.observations(messages)[-1]
        before = state["before_check_observation"]
        observations = [before, latest]
        if event["kind"] == "return_home":
            observations.insert(0, state["initial_observation"])
        prompt = "ACTIVE EVENT:\n" + json.dumps(event, ensure_ascii=False)
        prompt += "\nREFERENCE MAPPING:\n" + "\n".join(labels)
        prompt += "\nROBOT OBSERVATIONS: before the last action, then after it; for home, initial posture is prepended.\n"
        prompt += self.dialogue(observations, images)
        verdict, audit = runner.invoke("verify", VERIFY_INSTRUCTIONS, prompt, images, VERIFY_SCHEMA)
        approved = verdict["event_id"] == event["event_id"] and all(verdict[k] for k in
                   ["complete", "object_identity_matches", "destination_relation_matches",
                    "upright_and_released", "demonstrated_stage_preserved"])
        state["verification_history"].append({"event_id": event["event_id"], "verdict": verdict,
                                              "approved": approved, "model_call_index": audit["index"]})
        state["pending_check"] = False
        state["last_review"] = verdict
        if approved:
            state["completed_event_ids"].append(event["event_id"])
            if state["active_index"] + 1 < len(state["plan"]["events"]):
                state["active_index"] += 1
            else:
                state["all_events_reviewed"] = True
        return verdict

    @staticmethod
    def completion(tool, arguments, state, runner, origin, usage=None):
        return {"id": "codex_v4_" + uuid.uuid4().hex,
                "model": "gpt-6-astra" if origin == "model" else None,
                "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_" + uuid.uuid4().hex, "type": "function",
                    "function": {"name": tool, "arguments": json.dumps(arguments)}}]}}],
                "usage": usage or {},
                "bridge": {"version": "v4_guarded_sequence", "origin": origin, "total_model_calls": runner.used,
                           "active_event_id": state.get("active_index", 0) + 1,
                           "completed_event_ids": state.get("completed_event_ids", []),
                           "last_review": state.get("last_review"),
                           "event_bookkeeping": state.get("last_action")}}

    def decide(self, payload):
        run_id, turn, condition = payload["run_id"], int(payload["turn"]), payload["condition"]
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", run_id) and 0 <= turn < 100
        assert condition in ("no_demo", "human_ego")
        folder = self.root / "runs" / run_id
        runner = ModelRunner(folder)
        request_dir = folder / "control-requests" / f"{turn:03d}"
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if (request_dir / "response.json").exists():
            assert (request_dir / "request.sha256").read_text() == fingerprint
            return json.loads((request_dir / "response.json").read_text())
        request_dir.mkdir(parents=True, exist_ok=False)
        (request_dir / "request.sha256").write_text(fingerprint)
        state_path = folder / "state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {
            "condition": condition, "active_index": 0, "completed_event_ids": [],
            "verification_history": [], "pending_check": False, "last_review": None,
            "all_events_reviewed": False,
        }
        assert state["condition"] == condition
        messages = payload["messages"]
        manifest = self.demo()
        try:
            if "plan" not in state:
                plan, _, errors = self.plan(runner, messages, condition, manifest)
                state["plan"] = plan
                state["initial_observation"] = self.observations(messages)[-1]
                (folder / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False))
                if errors:
                    response = self.completion("give_up", {"reason": "Plan interpretation failed schema/provenance checks: " + "; ".join(errors),
                                                          "hindsight": "Harness rejected the model plan; counted as a policy failure."},
                                               state, runner, "plan_validation")
                    state_path.write_text(json.dumps(state))
                    (request_dir / "response.json").write_text(json.dumps(response, indent=2))
                    return response
            update_feedback(state,messages,self.observations(messages)[-1])
            if state["pending_check"]:
                latest = self.observations(messages)[-1]
                if latest != state["before_check_observation"]:
                    self.verify(runner, state, messages, manifest)
                else:
                    # An official planner repair can call us again without
                    # executing the requested action or producing a new view.
                    state["pending_check"] = False
                    state["last_review"] = {"complete": False,
                        "failure_or_uncertainty": "No new observation after the proposed action; do not assume it executed."}
            feedback = []
            for attempt in range(3):
                event = state["plan"]["events"][state["active_index"]]
                images, labels = self.ref_images(event["reference_frame_ids"], manifest)
                harness = {"condition": condition, "plan": state["plan"], "active_event": event,
                           "completed_event_ids": state["completed_event_ids"], "last_review": state["last_review"],
                           "all_events_reviewed": state["all_events_reviewed"],
                           "remaining_total_model_calls": runner.budget-runner.used,
                           "rejected_proposal_feedback": feedback,
                           "rgb_geometry": payload["rgb_geometry"],
                           "own_placements": state.get("own_placements",{}),
                           "initial_pose": measured(state["initial_observation"]),
                           "execution_feedback":state.get("feedback"), "blocked_close":state.get("blocked_close"),
                           "official_environment_still_running": True}
                prompt = "HARNESS STATE:\n" + json.dumps(harness, ensure_ascii=False)
                prompt += "\nREFERENCE EVIDENCE FOR ACTIVE EVENT:\n" + "\n".join(labels)
                prompt += "\nUNCHANGED OFFICIAL ROBOT TOOL SPECIFICATIONS:\n" + json.dumps(payload["tools"])
                prompt += "\nOFFICIAL VISIBLE DIALOGUE:\n" + self.dialogue([messages[1], *messages[max(2,len(messages)-13):]], images)
                system = messages[0]["content"] + EXECUTION_INSTRUCTIONS
                queued = state.get("queue", [])
                from_queue = bool(queued)
                if queued:
                    action = queued.pop(0)
                    audit = {"usage":{}}
                else:
                    action, audit = runner.invoke("act", system, prompt, images, ACTION_SCHEMA)
                    future = action.pop("following_waypoints")
                    state["queue"] = [next_step(action,w) for w in future[:7]] if action["tool"]=="move_eef" else []
                if action["phase"] == "test_lift" or action["request_completion_check"]:
                    state["queue"] = []
                errors = validate_action(action, event, condition == "human_ego")
                if event["acting_hand"] in ("left", "right") and action["tool"] == "move_eef":
                    arm = event["acting_hand"]
                    values = {item["dimension"]: item["value"] for item in action["targets"]}
                    if state.get("blocked_close")==arm and values.get(arm+"_gripper",1)<.1:
                        errors.append("Open descent obstructed: retreat, realign and reach an unobstructed open contact pose before closing.")
                    recovering = action["phase"] == "recover" or (
                        state.get("last_action", {}).get("phase") == "recover" and
                        state["last_action"].get("event_id") == event["event_id"])
                    if recovering and values.get(arm+"_gripper", 1) < .1 and any(
                            key.startswith(arm+"_") and key != arm+"_gripper" for key in values):
                        errors.append("Recovery: position the OPEN jaws first. Inspect the new wrist view before a separate stationary close.")
                if errors:
                    state["queue"] = []
                    feedback.append({"proposal": action, "errors": errors})
                    continue
                state["last_action"] = action
                state["pending_check"] = action["request_completion_check"] and action["tool"] == "move_eef"
                if state["pending_check"]:
                    state["before_check_observation"] = self.observations(messages)[-1]
                if action["tool"] == "move_eef" and not action["targets"]:
                    if action["phase"] == "inspect" and state["pending_check"]:
                        self.verify(runner, state, messages, manifest)
                        continue
                    feedback.append({"errors": ["move_eef needs targets unless requesting an observation-only completion review"]})
                    continue
                if action["tool"] == "move_eef":
                    arguments = {"targets": {v["dimension"]: v["value"] for v in action["targets"]},
                                 "note": f"[event {event['event_id']}; rank {event['object_rank_small_to_large']}; {action['phase']}; ref {action['reference_frame_ids']}] " + action["note"]}
                else:
                    arguments = {"reason": action["reason"], "hindsight": action["hindsight"]}
                response = self.completion(action["tool"], arguments, state, runner, "model_sequence" if from_queue else "model", audit["usage"])
                break
            else:
                state["alignment_rejections"] = feedback
                response = self.completion("give_up", {"reason": "Repeated event-alignment or action-format violations",
                                                       "hindsight": json.dumps(feedback)}, state, runner, "alignment_validation")
        except BudgetExhausted as error:
            response = self.completion("give_up", {"reason": "Harness total model-call budget exhausted",
                                                   "hindsight": str(error)}, state, runner, "budget_control")
        state_path.write_text(json.dumps(state))
        if turn == 0 and "plan" in state:
            response["bridge"]["plan"] = state["plan"]
        (request_dir / "response.json").write_text(json.dumps(response, indent=2))
        (request_dir / "progress.json").write_text(json.dumps({k: v for k, v in state.items()
                            if k not in ["initial_observation", "before_check_observation"]}, indent=2, ensure_ascii=False))
        print("CONTROL", run_id, turn, "model_calls", runner.used, "event", state["active_index"]+1,
              "completed", state["completed_event_ids"], flush=True)
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19661)
    args = parser.parse_args()
    bridge = Bridge(args.root)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers()
            self.wfile.write(b'{"ready":true,"model":"gpt-6-astra","harness":"v4_guarded_sequence"}')

        def do_POST(self):
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length < 20_000_000:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                with bridge.lock:
                    response = bridge.decide(payload)
                code = 200
            except Exception as error:
                response, code = {"error": f"{type(error).__name__}: {error}"}, 500
                print("BRIDGE_ERROR", response, flush=True)
            self.send_response(code); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    print("BRIDGE_READY", args.port, flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
