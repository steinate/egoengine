"""Execute short Astra-authored sequences using feedback from the official interface."""
import re

def measured(observation):
    text = "\n".join(p.get("text","") for p in observation["content"])
    return {k:float(v) for k,v in re.findall(r"(?m)^((?:right|left)_(?:[xyz]|(?:pitch|roll|yaw)_deg|gripper))=(-?[\d.]+)",text)}

def update_feedback(state, messages, obs):
    prev = state.get("last_action")
    if not prev or prev["tool"] != "move_eef":
        return
    event = state["plan"]["events"][prev["event_id"]-1]
    arm = event["acting_hand"]
    latest = measured(obs)
    targets = {t["dimension"]:t["value"] for t in prev["targets"]}
    refused = messages[-1].get("role") != "user" or any("unreachable" in str(m.get("content","")).lower() for m in messages[messages.index(obs)+1:] if m["role"]=="tool")
    reason = None
    if refused:
        reason = "Planner did not execute the waypoint. Replan from measured pose."
    for key,val in targets.items():
        if key not in latest or key.endswith("gripper"):
            continue
        if abs(latest[key]-val) > (9 if key.endswith("_deg") else .014):
            reason = "Measured pose differs from commanded waypoint. Inspect current images before moving."
    if arm in ("left","right"):
        grip = latest[arm+"_gripper"]
        pose = {k[len(arm)+1:]:v for k,v in latest.items() if k.startswith(arm+"_")}
        target_z = targets.get(arm+"_z")
        if target_z is not None and grip > .93 and latest[arm+"_z"]-target_z > .008:
            state["blocked_close"] = arm
            reason = "Open descent stopped above the intended band. Retreat vertically, realign XY/yaw from a fresh view, then reach a fresh open grasp target before closing."
        if not reason and target_z is not None and prev["phase"] in ("approach","recover") and grip>.93:
            if state.get("blocked_close") == arm and latest[arm+"_z"] < state.get("blocked_height",0)-.002:
                state.pop("blocked_close",None)
        if state.get("blocked_close")==arm and target_z is not None and latest[arm+"_z"]-target_z > .008:
            state["blocked_height"]=latest[arm+"_z"]
        if not reason and targets.get(arm+"_gripper",1)<.1:
            if grip < .035:
                reason = "The jaws fully closed. Reopen, withdraw and realign before descending."
            else:
                state["recent_close"] = dict(rank=event["object_rank_small_to_large"],pose=pose)
        if prev["phase"] in ["test_lift","transport"]:
            close=state.get("recent_close",{}).get("pose",{})
            if grip < .035 or (close and grip < .80*close["gripper"]):
                reason = "Gripper aperture collapsed after lifting. Inspect and re-localize; do not carry blind."
        if not reason and prev["phase"]=="release" and grip>.93:
            state.setdefault("own_placements",{})[str(event["object_rank_small_to_large"])]=dict(
                event=event["event_id"],arm=arm,release=pose,close=state.get("recent_close"))
    if reason:
        state["queue"]=[]
    state["feedback"]=reason

def next_step(first, waypoint):
    return {**first,"phase":waypoint["phase"],"note":waypoint["note"],"targets":waypoint["targets"],
            "request_completion_check":waypoint["request_completion_check"]}
