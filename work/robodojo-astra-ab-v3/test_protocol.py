import copy
import tempfile
import unittest
from pathlib import Path

from codex_bridge import Bridge
from protocol import validate_action, validate_plan


def event(number, hand, temporary):
    return {"event_id": number, "kind": "pick_place", "object_rank_small_to_large": 5,
            "acting_hand": hand, "reference_frame_ids": [number-1],
            "reference_start_s": number, "reference_end_s": number+.5,
            "temporary_placement": temporary}


def action():
    return {"tool": "move_eef", "targets": [{"dimension": "left_x", "value": -.1}],
            "event_id": 1, "object_rank_small_to_large": 5, "phase": "approach",
            "reference_frame_ids": [0], "deviation_reason": "", "request_completion_check": False}


class EventTests(unittest.TestCase):
    def test_repeated_object_relay_remains_two_events(self):
        plan = {"reference_available": True, "events": [event(1, "left", True), event(2, "right", False),
                {**event(3, "both", False), "kind": "return_home", "object_rank_small_to_large": 0}]}
        self.assertEqual(validate_plan(plan, 3, True), [])
        self.assertEqual([e["object_rank_small_to_large"] for e in plan["events"][:2]], [5, 5])
        a = action()
        a["event_id"] = 2
        self.assertTrue(validate_action(a, plan["events"][0], True))

    def test_wrong_arm_and_missing_reference_are_rejected(self):
        a = action()
        self.assertEqual(validate_action(a, event(1, "left", True), True), [])
        a["targets"] = [{"dimension": "right_gripper", "value": 0}]
        self.assertTrue(validate_action(a, event(1, "left", True), True))
        a = action(); a["reference_frame_ids"] = []
        self.assertTrue(validate_action(a, event(1, "left", True), True))
        self.assertEqual(validate_action(a, event(1, "left", True), False), [])

    def test_actor_claim_cannot_override_failed_visual_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            bridge = Bridge(Path(tmp))
            bridge.ref_images = lambda ids, manifest: ([], [])
            observation = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "unused"}}]}
            bridge.dialogue = lambda messages, images: "Current RGB observations"
            state = {"plan": {"events": [event(1, "left", True), event(2, "right", False)]},
                     "active_index": 0, "before_check_observation": observation,
                     "verification_history": [], "pending_check": True,
                     "completed_event_ids": [], "last_action": {"note": "I finished!"}}

            class Runner:
                approve = False
                def invoke(self, *args):
                    return {"event_id": 1, "complete": True, "object_identity_matches": True,
                            "destination_relation_matches": self.approve, "upright_and_released": True,
                            "demonstrated_stage_preserved": True}, {"index": 1}
            runner = Runner()
            bridge.verify(runner, state, [observation], {})
            self.assertEqual(state["active_index"], 0)
            self.assertEqual(state["completed_event_ids"], [])
            runner.approve = True
            bridge.verify(runner, state, [observation], {})
            self.assertEqual(state["active_index"], 1)
            self.assertEqual(state["completed_event_ids"], [1])


if __name__ == "__main__":
    unittest.main()
