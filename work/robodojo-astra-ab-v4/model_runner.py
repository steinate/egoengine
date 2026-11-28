"""Auditable, tool-disabled local Codex calls with a shared per-episode budget."""
import hashlib
import json
from pathlib import Path
import subprocess
import time

DISABLED = ["shell_tool", "multi_agent", "multi_agent_v2", "apps", "browser_use",
            "browser_use_external", "computer_use", "in_app_browser", "image_generation",
            "view_image", "skill_search", "sleep_tool", "memories", "external_agent_memory_import"]


class BudgetExhausted(Exception):
    pass


class ModelRunner:
    def __init__(self, folder, budget=100):
        self.folder, self.budget = Path(folder), budget
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "isolated").mkdir(exist_ok=True)

    @property
    def used(self):
        return len(list((self.folder / "model-calls").glob("*/request.json")))

    def invoke(self, kind, system, prompt, images, schema):
        index = self.used
        if index >= self.budget:
            raise BudgetExhausted("100 total model calls, including planning and verification, exhausted")
        folder = self.folder / "model-calls" / f"{index:03d}_{kind}"
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "system.txt").write_text(system)
        (folder / "prompt.txt").write_text(prompt)
        (folder / "schema.json").write_text(json.dumps(schema))
        cmd = ["codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
               "-C", str(self.folder / "isolated"), "-m", "gpt-6-astra", "-s", "read-only",
               "-c", 'model_reasoning_effort="medium"', "-c", 'web_search="disabled"',
               "-c", "project_doc_max_bytes=0", "-c", "features.skip_host_skill_discovery=true",
               "-c", "suppress_unstable_features_warning=true",
               "-c", "model_instructions_file=" + json.dumps(str(folder / "system.txt")),
               "--output-schema", str(folder / "schema.json"), "--json", "-o", str(folder / "output.json")]
        for feature in DISABLED:
            cmd += ["-c", f"features.{feature}=false"]
        for image in images:
            cmd += ["-i", str(image)]
        cmd += ["-"]
        (folder / "request.json").write_text(json.dumps({
            "model": "gpt-6-astra", "effort": "medium", "kind": kind, "model_call_index": index,
            "command": cmd, "images": [{"path": str(p), "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
                                       for p in images],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "system_sha256": hashlib.sha256(system.encode()).hexdigest()}, indent=2))
        started = time.monotonic()
        with (folder / "events.jsonl").open("w") as stdout, (folder / "stderr.log").open("w") as stderr:
            try:
                proc = subprocess.run(cmd, input=prompt, text=True, stdout=stdout, stderr=stderr, timeout=240)
            except subprocess.TimeoutExpired:
                (folder / "transport-timeout.txt").write_text("No action sent. Repeating on the same observation.")
                if index and (folder.parent / f"{index-1:03d}_{kind}" / "transport-timeout.txt").exists():
                    raise
                return self.invoke(kind, system, prompt, images, schema)
        if proc.returncode:
            raise RuntimeError(f"Codex exited {proc.returncode}: {folder}")
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines() if line.strip()]
        for event in events:
            if event.get("type") == "item.completed" and event.get("item", {}).get("type") not in ("agent_message", "reasoning", "error"):
                raise RuntimeError("Unexpected native Codex tool use")
        result = json.loads((folder / "output.json").read_text())
        usage = next((e.get("usage", {}) for e in reversed(events) if e.get("type") == "turn.completed"), {})
        audit = {"index": index, "kind": kind, "latency_s": time.monotonic()-started, "usage": usage}
        (folder / "completion.json").write_text(json.dumps(audit, indent=2))
        print("MODEL", self.folder.name, index, kind, round(audit["latency_s"], 1), flush=True)
        return result, audit
