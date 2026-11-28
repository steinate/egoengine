"""Transport isolation and action fidelity checks; never invoke a real model."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from codex_bridge import Bridge


class TransportTests(unittest.TestCase):
    def test_isolation_mapping_and_idempotence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            demo = root / "demonstration"
            demo.mkdir()
            image = b"demo image bytes"
            (demo / "001.jpg").write_bytes(image)
            (demo / "manifest.json").write_text(json.dumps({"frames": [{
                "file": "001.jpg", "time_s": 0,
                "sha256": hashlib.sha256(image).hexdigest()}]}))
            bridge = Bridge(root)
            received = []

            def fake_run(command, *, input, text, stdout, stderr, timeout):
                received.append((command, input))
                decision = Path(command[command.index("-o") + 1])
                decision.write_text(json.dumps({"tool": "move_eef", "targets": [
                    {"dimension": "left_x", "value": 0.12}], "note": "test",
                    "reason": "", "hindsight": ""}))
                stdout.write(json.dumps({"type": "turn.completed", "usage": {}}) + "\n")
                return subprocess.CompletedProcess(command, 0)

            def payload(run, condition):
                return {"run_id": run, "turn": 0, "condition": condition, "tools": [],
                        "messages": [{"role": "system", "content": "Official policy prompt"},
                                     {"role": "user", "content": [{"type": "image_url",
                                      "image_url": {"url": "data:image/jpeg;base64," +
                                                    base64.b64encode(b"observation").decode()}}]}]}

            with patch("codex_bridge.subprocess.run", fake_run):
                a = bridge.decide(payload("a", "no_demo"))
                b = bridge.decide(payload("b", "human_ego"))
                self.assertEqual(a, bridge.decide(payload("a", "no_demo")))
            self.assertEqual(len(received), 2)
            self.assertEqual(received[0][0].count("-i"), 1)
            self.assertEqual(received[1][0].count("-i"), 2)
            self.assertNotIn("REFERENCE DEMONSTRATION", received[0][1])
            self.assertIn("REFERENCE DEMONSTRATION", received[1][1])
            self.assertEqual(json.loads(b["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]),
                             {"targets": {"left_x": 0.12}, "note": "test"})
            for command, _ in received:
                self.assertIn("features.shell_tool=false", command)
                self.assertIn("features.multi_agent=false", command)
                self.assertIn("--ephemeral", command)
                self.assertEqual(command[command.index("-m") + 1], "gpt-6-astra")


if __name__ == "__main__":
    unittest.main()
