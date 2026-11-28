"""Run unmodified official RoboDojo evaluation with a local Codex transport.

Only the policy's inference client is replaced. Official observation handling,
EEF parsing, motion planning, step accounting, reset, and success remain upstream.
"""

from rgb_grasp import measure
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

import numpy as np

ROOT = Path(os.environ["ROBODOJO_ROOT"]).resolve()
sys.path[:0] = [str(ROOT), str(ROOT / "XPolicyLab")]
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import deploy as official
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.docs import eef_docs_from_joint_docs
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.policy import EefAgentPolicy
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import InfrastructureFailure


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def snapshot(env):
    objects = env.scene_manager.get_objects(env_ids=[0], object_type="rigid")
    poses = {}
    for key, obj in sorted(objects.items()):
        position, quaternion = obj.get_world_pose()
        poses[key] = np.r_[array(position).reshape(3), array(quaternion).reshape(4)].tolist()
    manager = env.robot_manager
    return {
        "objects": poses,
        "joint_position": [array(manager.get_joint(robot)[0]).tolist() for robot in manager.robot_list],
        "ee_pose": [array(manager.get_real_endpose(robot, is_relative=False)[0]).tolist() for robot in manager.robot_list],
        "gripper_position": [array(manager.get_end_effector_real_val(robot)[0]).tolist() for robot in manager.robot_list],
        "steps": list(env.take_action_cnt), "step_limit": env.step_lim,
        "official_success_flags": list(env.success), "official_end_flags": list(env.end_flag),
        "remaining_official_checks": repr(env.reward_manager.check_list),
    }


class CodexClient:
    def __init__(self, env):
        self.env, self.turn = dict(env), 0

    def complete(self, messages, tools):
        if self.env.get("CODEX_AB_SMOKE") == "1":
            return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [{
                "id": "diagnostic_smoke", "type": "function", "function": {"name": "give_up",
                "arguments": json.dumps({"reason": "Unscored transport smoke test", "hindsight": "No policy evaluation performed"})}}]}}]}
        payload = {"run_id": self.env["ROBODOJO_RUN_ID"], "condition": self.env["CODEX_AB_CONDITION"],
                   "rgb_geometry": self.geometry, "turn": self.turn, "messages": messages, "tools": tools}
        self.turn += 1
        request = urllib.request.Request(self.env["CODEX_AB_BRIDGE_URL"],
                                         data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=1200) as response:
                result = json.load(response)
            audit = result.get("bridge", {})
            folder = Path(self.env["CODEX_AB_RUN_DIR"])
            with (folder / "harness-progress.jsonl").open("a") as stream:
                stream.write(json.dumps(audit) + "\n")
            if audit.get("plan"):
                (folder / "demo-plan.json").write_text(json.dumps(audit["plan"], indent=2))
            return result
        except Exception as error:
            raise InfrastructureFailure(f"Local Codex bridge failed: {type(error).__name__}: {error}") from None


class PairedPolicy(EefAgentPolicy):
    def __init__(self, *, task_env, **kwargs):
        self.task_env = task_env
        super().__init__(**kwargs)

    def act(self, observation):
        # This evaluator-only state never enters CodexClient's request.
        path = Path(os.environ["CODEX_AB_RUN_DIR"]) / "evaluator-states.jsonl"
        with path.open("a") as stream:
            stream.write(json.dumps(snapshot(self.task_env)) + "\n")
        self._client.geometry = measure(self.task_env.camera_manager, observation.images)
        return super().act(observation)

    def audit_config(self):
        audit = super().audit_config()
        audit.update(transport="codex_cli", model="gpt-6-astra", azure_endpoint=None,
                     provider_keys=0, api_version=None,
                     condition=os.environ["CODEX_AB_CONDITION"], harness_version="v4_guarded_sequence", total_model_call_limit=100,
                     context_representation="2 fps demonstration parsed into ordered grasp-release events; focused event frames and independent RGB completion checks; no expert actions or object coordinates",
                     codex_reasoning_history="Visible official dialogue replayed each call; hidden reasoning not carried between CLI invocations")
        audit["policy_config"].update(api_style="codex_cli_structured_json", hard_timeout_s=240)
        return audit


def factory(*, action_spec, env, task_env):
    return PairedPolicy(task_env=task_env,
                        action_spec=replace(action_spec, docs=eef_docs_from_joint_docs(action_spec.docs)),
                        env=env, planner=official._planner(task_env), client=CodexClient(env))


def install():
    upstream_episode = official.eval_one_episode
    official._policy_factory = factory

    def evaluated_episode(TASK_ENV, model_client):
        folder = Path(os.environ["CODEX_AB_RUN_DIR"])
        folder.mkdir(parents=True, exist_ok=True)
        initial = snapshot(TASK_ENV)
        assert initial["step_limit"] == 1050 and initial["steps"] == [0]
        (folder / "initial-state.json").write_text(json.dumps(initial, indent=2))
        from omegaconf import OmegaConf
        # Original config belongs to the official environment, not the model.
        config = getattr(TASK_ENV, "config", None)
        if config is not None:
            (folder / "resolved-config.yml").write_text(OmegaConf.to_yaml(config))
        try:
            return upstream_episode(TASK_ENV, model_client)
        finally:
            (folder / "final-state.json").write_text(json.dumps(snapshot(TASK_ENV), indent=2))
            (folder / "official-output-directory.txt").write_text(str(Path(TASK_ENV.save_dir).resolve()))

    official.eval_one_episode = evaluated_episode
