"""Supply a successful episode's EEF tool arguments to a fresh official evaluator."""
import json
import os
from pathlib import Path

import policy_bridge as bridge


def install():
    source = json.loads(Path(os.environ["REPLAY_TRACE"]).read_text())
    if not source["official_success"] or source["in_progress"]:
        raise ValueError("Expected a finished successful source episode")
    records = source["transcript"]

    def complete(self, messages, tools):
        if self.turn >= len(records):
            raise bridge.InfrastructureFailure("Recorded controls exhausted before episode ended")
        rec = records[self.turn]
        if rec["policy_step"] != self.policy_step:
            raise bridge.InfrastructureFailure(
                f"Planner diverged at call {self.turn + 1}: expected policy step "
                f"{rec['policy_step']}, got {self.policy_step}"
            )
        self.turn += 1
        return {"id": f"offline-replay-{self.turn}", "model": "recorded-eef-controls",
                "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"replay-{self.turn}", "type": "function", "function": {
                        "name": rec["tool"], "arguments": json.dumps(rec["arguments"])}}]}}]}

    original_act = bridge.PairedPolicy.act
    def act(self, observation):
        self._client.policy_step = observation.step
        return original_act(self, observation)

    original_config = bridge.PairedPolicy.audit_config
    def audit_config(self):
        audit = original_config(self)
        audit.update(transport="offline_recorded_controls", model="recorded-eef-controls",
                     context_representation="Recorded official EEF commands, no model calls",
                     codex_reasoning_history=None, source_run_id=source["run_id"])
        return audit

    bridge.CodexClient.complete = complete
    bridge.PairedPolicy.act = act
    bridge.PairedPolicy.audit_config = audit_config
    bridge.install()
