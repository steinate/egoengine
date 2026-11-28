"""Video-event schemas and deterministic intent/progress gates, without scene truth."""
def obj(properties):
    return {"type": "object", "additionalProperties": False, "properties": properties, "required": list(properties)}


STRING = {"type": "string"}
INTEGER = {"type": "integer"}
BOOLEAN = {"type": "boolean"}
FRAMES = {"type": "array", "items": INTEGER}
EVENT = obj({
    "event_id": INTEGER,
    "kind": {"type": "string", "enum": ["pick_place", "return_home"]},
    "object_rank_small_to_large": INTEGER,
    "object_identity": STRING,
    "acting_hand": {"type": "string", "enum": ["left", "right", "both"]},
    "source_region": STRING, "grasp_description": STRING,
    "lift_and_transport": STRING, "destination_relation": STRING,
    "temporary_placement": BOOLEAN, "success_visual_test": STRING,
    "reference_frame_ids": FRAMES, "reference_start_s": {"type": "number"},
    "reference_end_s": {"type": "number"}, "uncertainty": STRING,
})
PLAN_SCHEMA = obj({"reference_available": BOOLEAN, "scene_identities": STRING,
                   "events": {"type": "array", "items": EVENT}, "uncertainties": STRING})
DIMENSIONS = [f"{arm}_{axis}" for arm in ("left", "right")
              for axis in ("x", "y", "z", "pitch_deg", "roll_deg", "yaw_deg", "gripper")]
ACTION_SCHEMA = obj({
    "tool": {"type": "string", "enum": ["move_eef", "give_up"]},
    "targets": {"type": "array", "items": obj({"dimension": {"type": "string", "enum": DIMENSIONS},
                                               "value": {"type": "number"}})},
    "note": STRING, "reason": STRING, "hindsight": STRING,
    "event_id": INTEGER, "object_rank_small_to_large": INTEGER,
    "phase": {"type": "string", "enum": ["clear_workspace", "approach", "grasp", "test_lift", "transport",
                                             "place", "release", "retreat", "home", "recover", "inspect"]},
    "reference_frame_ids": FRAMES, "current_visual_evidence": STRING,
    "request_completion_check": BOOLEAN, "deviation_reason": STRING,
})
WAYPOINT = obj({key: ACTION_SCHEMA["properties"][key] for key in
                ("phase","targets","note","request_completion_check")})
ACTION_SCHEMA["properties"]["following_waypoints"] = {"type":"array", "items":WAYPOINT}
ACTION_SCHEMA["required"].append("following_waypoints")
VERIFY_SCHEMA = obj({"event_id": INTEGER, "object_identity_matches": BOOLEAN,
                     "destination_relation_matches": BOOLEAN, "upright_and_released": BOOLEAN,
                     "demonstrated_stage_preserved": BOOLEAN, "complete": BOOLEAN,
                     "current_image_evidence": STRING, "reference_frame_ids": FRAMES,
                     "failure_or_uncertainty": STRING, "recommended_correction": STRING})

PLAN_INSTRUCTIONS = """You are the visual task-plan interpreter for a robot evaluation.
Use only the supplied images and task description. Do not invoke native tools.
If a reference demonstration is supplied, reconstruct its ACTUAL chronological
grasp-release episodes, not a new plan that merely reaches the same final goal.
Do not merge repeated manipulations of the same object. Preserve every temporary
table placement, regrasp, hand change, and relay between workspaces as a separate
event. Distinguish temporary placements from final goal placements. Describe the
observed grasp, lift clearance, transport route, destination relation, and an
observable completion test. Identify objects consistently by their relative size
and appearance; rank 1 is the smallest. Use source frame IDs as evidence. Do not
invent world coordinates or recover robot joint trajectories. Camera coordinates
are not robot world coordinates. Record uncertainty rather than silently changing
the demonstrated sequence. Include return_home as the final event if required by
the task. Without a demonstration, construct a plan from the current robot images
and the task, using the same event schema, empty reference_frame_ids, and -1 times.
Event IDs must be sequential starting at 1. Use rank 0 for return_home."""

EXECUTION_INSTRUCTIONS = """
Execution harness v4: the plan below is persistent and its ACTIVE EVENT is binding.
For a video-derived plan, reproduce its object order, temporary placements, hand
changes and final placement relations. Do not substitute your own sorting order.
Reference frames describe the demonstrated event, NOT the current scene. Infer
robot coordinates from CURRENT robot observations and proprioception. Do not copy
human image pixels or human joint angles into world targets.
The current RGB silhouettes have calibrated world estimates in rgb_geometry. Match
the desired doll to a head_bbox_px in current head-camera pixels. Read its stack
of multi-view horizontal slices, xyz center and world x/y width in metres.
Occlusion can shrink slices. Single-view midpoint assumes table support; NEVER
use that estimate for a carried or tipped object. Use similar-sized neighbor
slices across nearby heights to find a secure band under the bulb, avoiding
the beak and sloping crown. Choose a jaw axis across the narrower diameter.
Approach open directly above this band, align before descending. Use a short
vertical test lift (8-12 mm). Check both observed jaw opening and whether the
object moved with the jaws. Carry low over clear table, avoid unnecessary extra
vertical lift. If opening drops to zero or the doll slips, withdraw open, remeasure
from fresh views, realign XY above it, then descend with jaws OPEN. On the next
observation close only if fingers straddle it. Never combine the recovery descent
and closure. If the target tipped, estimate its actual orientation before contact.
Plan efficient combined free-space approach and retreat movements. Estimate row
alignment metrically using the supporting positions of previously placed dolls.
Return exactly one robot action plus event bookkeeping. Name the active event and
object rank, cite its supplied reference frame IDs, and describe visible evidence
from the current images. Do not silently skip an intermediate transfer or switch
the working arm. You may park the other arm in clear_workspace, with an explicit
reason, but may not use that as an unrecorded grasp. An explicit recover action
may use another arm only with a recorded, observation-based reason, while keeping
the same active object and destination. This never permits skipping a staging
event or changing object order. Recover a failed grasp of the
active object before advancing. Empty the reason/hindsight fields for move_eef.
Request a completion check after release AND retreat so the object is visible,
stable, upright and no longer supported by the hand. A separate visual reviewer
must approve completion; your assertion alone does not advance the plan. A home
event requires both arms to return to their starting poses. Preserve the current
scene while doing so. Total model calls include plan interpretation and review;
the remaining total budget in the harness state is authoritative. Do not invoke
native Codex tools. Your JSON is converted to the unchanged official robot tool.
"""

VERIFY_INSTRUCTIONS = """You independently review completion of ONE planned event.
Use only the supplied current robot RGB views, the planned event and any reference
video frames. Do not use tools, simulator state, hidden coordinates, or the actor's
confidence as evidence. Distinguish reference images from current observations.
Check the correct object's identity, the intended relative destination, upright
placement, release from the hand and preservation of the demonstrated intermediate
stage. A temporary staging placement is a required event, not a task mistake.
For return_home, check visible arm posture using the supplied starting observation
and current proprioception. If views are occluded or ambiguous, complete=false and
request a clearer observation. Judge relations, not equal pixel coordinates across
different human/robot cameras. A local event check never replaces official success.
Only set complete=true when all four boolean checks are true."""


def validate_plan(plan, frame_count, has_demo):
    errors = []
    if plan["reference_available"] != has_demo:
        errors.append("reference availability mismatch")
    if not plan["events"]:
        errors.append("empty plan")
    previous_start = -1
    for i, event in enumerate(plan["events"], 1):
        if event["event_id"] != i:
            errors.append("event IDs are not sequential")
        ids = event["reference_frame_ids"]
        if has_demo:
            if not ids or len(ids) > 8 or any(not 0 <= n < frame_count for n in ids):
                errors.append(f"event {i}: missing or invalid visual evidence")
            if event["reference_start_s"] < previous_start or event["reference_end_s"] < event["reference_start_s"]:
                errors.append(f"event {i}: nonchronological interval")
            previous_start = event["reference_start_s"]
        elif ids:
            errors.append("baseline has reference evidence")
    if plan["events"] and plan["events"][-1]["kind"] != "return_home":
        errors.append("missing final return_home")
    return errors


def validate_action(action, event, has_demo):
    if action["tool"] == "give_up":
        return []
    errors = []
    if action["event_id"] != event["event_id"] or action["object_rank_small_to_large"] != event["object_rank_small_to_large"]:
        errors.append("action attempts a different event/object; finish the active event first")
    if has_demo and (not action["reference_frame_ids"] or not set(action["reference_frame_ids"]) <= set(event["reference_frame_ids"])):
        errors.append("cite visual evidence belonging to the active demonstrated event")
    if not has_demo and action["reference_frame_ids"]:
        errors.append("no demonstration exists in this condition")
    keys = [item["dimension"] for item in action["targets"]]
    if len(set(keys)) != len(keys):
        errors.append("duplicate target dimensions")
    other = "right" if event["acting_hand"] == "left" else "left"
    if event["acting_hand"] != "both" and any(k.startswith(other + "_") for k in keys):
        if action["phase"] not in ("clear_workspace", "recover") or not action["deviation_reason"]:
            errors.append("use the event's working arm; parking or recovery with another arm requires a recorded reason")
        if action["phase"] == "clear_workspace" and any(t["dimension"] == other + "_gripper" and t["value"] < .99 for t in action["targets"]):
            errors.append("parking cannot close the nonworking gripper")
    if action["request_completion_check"] and action["phase"] not in ("release", "retreat", "home", "inspect"):
        errors.append("completion is checked after release/retreat, not during grasp or transport")
    return errors

EXECUTION_INSTRUCTIONS += """
You can author a short sequence for ONE active event. Supply following_waypoints
after the immediate action. Each goes through the official planner separately.
A tracking error, refusal or lost aperture discards the remainder. A test lift
always returns control to you with fresh images before transport. Use sequences
to go open above your chosen grasp band, descend in one vertical move and close
stationary, then test lift 10-15 mm. Once verified, combine low horizontal carry,
descent to the measured grasp height, release and retreat with completion check.
Avoid chains of 4 mm free-space descents. Do not add rotations unless needed.
For transfers, select staging accessible from BOTH bases, near the workspace
midline, left and slightly forward of the preceding object. Place the central
doll with space on both sides. own_placements stores the observed world grasp
point and yaw when objects were released in this episode. For regrasp of the
same stationary doll, use its release point, height and jaw orientation as
the initial target for the other arm. Verify against current RGB. Do not move
up to the crown or offset sideways merely because a wrist occludes the band.
For a new size, use the measured contact height above the tabletop for a
previous similar upright doll scaled by relative diameter. Reserve space on
the row for other sizes; use own placements to set a common world y.
When returning home use saved initial proprioception and retract/rotate clear
of objects. If all events reviewed but environment remains active, inspect row
and restore actual initial tool orientation as well as XYZ.
"""

EXECUTION_INSTRUCTIONS += """
When an open descent stalls high, the jaws may be pressing the crown or wide body.
Withdraw, find the head center from wrist RGB and use the clearance on both sides
of the head, including finger thickness. Default to the top-down orientation with
zero yaw unless the finger opening demonstrably cannot span that width. Do not
interpret seeing yellow between the fingertips as proof of a secure pinch.
Choose staging close to x=0 (between robot bases) and keep relative order by
putting the medium doll modestly to its right when possible. Partition row space
before moving the first doll. Use a straight, low horizontal carry with only
15-25 mm clearance over bare table; after a failed descent don't use the crown
at the stalled height to transport. Preserve upright throughout.
"""
