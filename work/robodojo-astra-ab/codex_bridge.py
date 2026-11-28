"""Loopback bridge: official policy messages -> authenticated local Codex CLI.

No Codex credentials leave this machine. The policy receives only the JSON
decision; it cannot access the evaluator's filesystem, shell, or scene state.
"""

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid

DIMENSIONS = [f"{arm}_{axis}" for arm in ("left", "right")
              for axis in ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg", "gripper")]
SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "tool": {"type": "string", "enum": ["move_eef", "give_up"]},
        "targets": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "properties": {"dimension": {"type": "string", "enum": DIMENSIONS},
                           "value": {"type": "number"}},
            "required": ["dimension", "value"]}},
        "note": {"type": "string"}, "reason": {"type": "string"},
        "hindsight": {"type": "string"},
    },
    "required": ["tool", "targets", "note", "reason", "hindsight"],
}
DISABLED = ["shell_tool", "multi_agent", "multi_agent_v2", "apps", "browser_use",
            "browser_use_external", "computer_use", "in_app_browser", "image_generation",
            "view_image", "skill_search", "sleep_tool"]


class Bridge:
    def __init__(self, root, model="gpt-6-astra"):
        self.root, self.model = root.resolve(), model
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "isolated").mkdir(exist_ok=True)
        (self.root / "images").mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.schema = self.root / "schema.json"
        self.schema.write_text(json.dumps(SCHEMA))

    def decide(self, payload):
        run_id, turn = payload["run_id"], int(payload["turn"])
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", run_id)
        assert 0 <= turn < 100
        condition = payload["condition"]
        assert condition in ("no_demo", "human_ego", "smoke")
        folder = self.root / "calls" / run_id / f"{turn:03d}"
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        if (folder / "response.json").exists():
            assert (folder / "request.sha256").read_text() == fingerprint, "Conflicting retry"
            return json.loads((folder / "response.json").read_text())
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "request.sha256").write_text(fingerprint)
        attachments, lines = [], []
        messages = json.loads(json.dumps(payload["messages"]))
        system = messages.pop(0)
        assert system["role"] == "system"
        instructions = system["content"] + (
            "\n\nTransport: serialize exactly one robot function call as the required JSON. "
            "For move_eef, targets is a list of dimension/value pairs; reason and hindsight are empty. "
            "For give_up, targets is empty and reason/hindsight explain the decision. "
            "This structured JSON is the robot tool call. Do not invoke any Codex tools. "
            "Only use supplied observations, dialogue, and any supplied demonstration."
        )
        (folder / "instructions.txt").write_text(instructions)

        def attach(path, description):
            attachments.append(path)
            return f"[Attached image {len(attachments)}: {description}]"

        if condition == "human_ego":
            demo = json.loads((self.root / "demonstration/manifest.json").read_text())
            lines.append("REFERENCE DEMONSTRATION: chronological human ego video frames. "
                         "This is a prior successful demonstration, not the current robot scene. "
                         "Use it as visual context; estimate robot motions from current observations.")
            for frame in demo["frames"]:
                path = self.root / "demonstration" / frame["file"]
                assert hashlib.sha256(path.read_bytes()).hexdigest() == frame["sha256"]
                lines.append(attach(path, f"reference human ego t={frame['time_s']:.2f}s"))
            lines.append("END OF REFERENCE DEMONSTRATION")
        for index, message in enumerate(messages):
            copy = dict(message)
            if isinstance(copy.get("content"), list):
                content = []
                for part in copy["content"]:
                    if part.get("type") != "image_url":
                        content.append(part)
                        continue
                    uri = part["image_url"]["url"]
                    assert uri.startswith("data:image/")
                    data = base64.b64decode(uri.split(",", 1)[1], validate=True)
                    digest = hashlib.sha256(data).hexdigest()
                    suffix = ".png" if uri.startswith("data:image/png") else ".jpg"
                    path = self.root / "images" / (digest + suffix)
                    if not path.exists():
                        path.write_bytes(data)
                    content.append({"type": "text", "text": attach(path, f"dialogue message {index}, camera image")})
                copy["content"] = content
            lines.append(json.dumps(copy, ensure_ascii=False))
        prompt = "Robot tool specifications:\n" + json.dumps(payload["tools"], ensure_ascii=False)
        prompt += "\n\nChronological dialogue and attached-image mapping:\n" + "\n".join(lines)
        prompt += "\n\nReturn the next robot function call using the JSON schema."
        (folder / "prompt.txt").write_text(prompt)
        command = ["codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
                   "-C", str(self.root / "isolated"), "-m", self.model, "-s", "read-only",
                   "-c", 'model_reasoning_effort="medium"', "-c", 'web_search="disabled"',
                   "-c", "project_doc_max_bytes=0", "-c", "features.skip_host_skill_discovery=true",
                   "-c", "suppress_unstable_features_warning=true",
                   "-c", "model_instructions_file=" + json.dumps(str(folder / "instructions.txt")),
                   "--output-schema", str(self.schema), "--json", "-o", str(folder / "decision.json")]
        for feature in DISABLED:
            command += ["-c", f"features.{feature}=false"]
        for path in attachments:
            command += ["-i", str(path)]
        command += ["-"]
        started = time.monotonic()
        (folder / "request-audit.json").write_text(json.dumps({
            "model": self.model, "reasoning_effort": "medium", "condition": condition,
            "command": command, "attached_images": [str(p) for p in attachments],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "tool_spec_sha256": hashlib.sha256(json.dumps(payload["tools"], sort_keys=True).encode()).hexdigest(),
        }, indent=2))
        with (folder / "events.jsonl").open("w") as output, (folder / "stderr.log").open("w") as error:
            result = subprocess.run(command, input=prompt, text=True, stdout=output, stderr=error, timeout=240)
        if result.returncode:
            raise RuntimeError(f"Codex failed, exit {result.returncode}; see {folder.name}/stderr.log")
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines() if line.strip()]
        for event in events:
            item = event.get("item", {})
            if event.get("type") == "item.completed" and item.get("type") not in ("agent_message", "reasoning", "error"):
                raise RuntimeError(f"Unexpected Codex tool use: {item.get('type')}")
        decision = json.loads((folder / "decision.json").read_text())
        if decision["tool"] == "move_eef":
            targets = {item["dimension"]: item["value"] for item in decision["targets"]}
            assert len(targets) == len(decision["targets"])
            arguments = {"targets": targets, "note": decision["note"]}
        else:
            arguments = {"reason": decision["reason"], "hindsight": decision["hindsight"]}
        usage = next((x.get("usage", {}) for x in reversed(events) if x.get("type") == "turn.completed"), {})
        response = {"id": "codex_" + uuid.uuid4().hex, "model": self.model,
                    "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
                        "id": "call_" + uuid.uuid4().hex, "type": "function",
                        "function": {"name": decision["tool"], "arguments": json.dumps(arguments)},
                    }]}}], "usage": usage,
                    "bridge": {"transport": "codex_cli", "latency_s": time.monotonic() - started}}
        (folder / "response.json").write_text(json.dumps(response, indent=2))
        print("DECISION", run_id, turn, condition, decision["tool"], round(time.monotonic() - started, 1), flush=True)
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=19641)
    args = parser.parse_args()
    bridge = Bridge(args.root)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200); self.end_headers()
            self.wfile.write(b'{"ready":true,"model":"gpt-6-astra","transport":"codex_cli"}')

        def do_POST(self):
            try:
                length = int(self.headers["Content-Length"])
                if not 0 < length < 20_000_000:
                    raise ValueError("Invalid request size")
                payload = json.loads(self.rfile.read(length))
                with bridge.lock:
                    response = bridge.decide(payload)
                status = 200
            except Exception as error:
                response, status = {"error": f"{type(error).__name__}: {error}"}, 500
                print("BRIDGE_ERROR", response["error"], flush=True)
            self.send_response(status); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    print("BRIDGE_READY", args.port, flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
