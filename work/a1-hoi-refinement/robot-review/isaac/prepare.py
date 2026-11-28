"""Compose the source replay, official robot USD links, recorded joints, and the Worker camera."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
ASSETS = Path("/sim-oss/myData-A1/sim/official_sim_assets")


def write(prim, matrices):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    op = xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "review")
    to_gf = lambda m: Gf.Matrix4d(m.T.tolist())
    op.Set(to_gf(matrices[0]))
    if not np.allclose(matrices, matrices[:1], atol=2e-7, rtol=0):
        for i, m in enumerate(matrices):
            op.Set(to_gf(m), i)


def relative(joint, q):
    anchors = []
    for i in "01":
        value = joint.GetAttribute("physics:localRot" + i).Get()
        anchor = np.eye(4)
        anchor[:3, :3] = Rotation.from_quat(
            [*value.GetImaginary(), value.GetReal()]
        ).as_matrix()
        anchor[:3, 3] = joint.GetAttribute("physics:localPos" + i).Get()
        anchors.append(anchor)
    motion = np.repeat(np.eye(4)[None], len(q), axis=0)
    if not joint.IsA(UsdPhysics.FixedJoint):
        axis = np.eye(3)["XYZ".index(joint.GetAttribute("physics:axis").Get())]
        if joint.IsA(UsdPhysics.PrismaticJoint):
            motion[:, :3, 3] = q[:, None] * axis
        else:
            motion[:, :3, :3] = Rotation.from_rotvec(q[:, None] * axis).as_matrix()
    return anchors[0] @ motion @ np.linalg.inv(anchors[1])


def make(row):
    k = row["key"]
    out = HERE / k
    out.mkdir(exist_ok=True)
    replaced = k == "close_the_laptop"
    root = RUN / "a1-hoi-refinement" if replaced else RUN
    raw = (root / "inputs" if replaced else RUN / "a1-articulation") / k
    source = root / "a1-five-replays" / ("art_" + k) / "replay.usdc"
    meta = json.loads((raw / "source.json").read_text())
    tab = pq.read_table(meta["table"])

    def val(name):
        return np.asarray(tab[name].to_pylist())

    def matrix(name):
        arr = val(name)
        m = np.repeat(np.eye(4)[None], len(arr), axis=0)
        m[:, :3, 3] = arr[:, :3]
        m[:, :3, :3] = Rotation.from_quat(arr[:, [4, 5, 6, 3]]).as_matrix()
        return m

    old = RUN / "a1-hoi-refinement" / (k + "-" + row["variant"])
    render = json.loads((old / "render.json").read_text())
    w = np.load(old / "worker.npz")
    assert (
        render["source_stage_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert np.array_equal(val("frame_index"), w["source_frame"]) and np.array_equal(
        val("timestamp"), w["time"]
    )
    n = len(w["time"])
    robot = matrix("states.robot_to_env_pose")
    family = (
        "franka"
        if "states.joint.position" in tab.schema.names
        else ("lift2" if "/lift2/" in str(meta.get("raw")) else "split_aloha_mid_360")
    )
    stage = Usd.Stage.CreateNew(str(out / "comparison.usda"))
    stage.GetRootLayer().subLayerPaths = [str(source)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetTimeCodesPerSecond(30)
    stage.SetEndTimeCode(n - 1)
    rig = UsdGeom.Xform.Define(stage, "/World/ReviewArms").GetPrim()
    rig.GetReferences().AddReference(str(ASSETS / family / "robot.usd"))
    js = {p.GetName(): p for p in Usd.PrimRange(rig) if p.IsA(UsdPhysics.Joint)}
    kept = set()
    err = {}
    for side, pre in (
        [("right", "panda_")]
        if family == "franka"
        else [("left", "fl_"), ("right", "fr_")]
    ):
        solo = family == "franka"
        tag = "" if solo else side + "_"
        ee = matrix("states." + tag + "ee_to_robot_pose")
        inbase = matrix(
            "states." + tag + "ee_to_" + ("" if solo else side + "_") + "armbase_pose"
        )
        base = robot @ ee @ np.linalg.inv(inbase)
        angles = val("states." + tag + "joint.position")
        gap = val("states." + tag + "gripper.position").reshape(n)
        seq = [
            (pre + "joint" + str(i + 1), angles[:, i]) for i in range(angles.shape[1])
        ]
        if solo:
            seq.extend(
                [
                    ("panda_joint8", np.zeros(n)),
                    ("panda_hand_joint", np.zeros(n)),
                    ("panda_finger_joint1", gap / 2),
                    ("panda_finger_joint2", gap / 2),
                ]
            )
        else:
            seq.extend([(pre + "joint7", gap / 2), (pre + "joint8", -gap / 2)])
        origin = js[seq[0][0]].GetRelationship("physics:body0").GetTargets()[0]
        transforms = {origin: base}
        for name, values in seq:
            j = js[name]
            p, c = [j.GetRelationship("physics:body" + i).GetTargets()[0] for i in "01"]
            transforms[c] = transforms[p] @ relative(j, values)
        end = next(
            m
            for p, m in transforms.items()
            if p.name == ("panda_hand" if solo else "link6")
        )
        delta = np.linalg.inv(robot @ ee) @ end
        err[side] = [
            float(np.linalg.norm(delta[:, :3, 3], axis=1).max()),
            float(np.rad2deg(Rotation.from_matrix(delta[:, :3, :3]).magnitude()).max()),
        ]
        print("FK", k, side, err[side], flush=True)
        for p, m in transforms.items():
            prim = stage.GetPrimAtPath(p)
            parent = np.asarray(
                UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(0)
            ).T
            write(prim, np.linalg.inv(parent) @ m)
            kept.add(str(p))
    # Bodywork and head cameras can enclose the observer at this eye location.
    for p in list(Usd.PrimRange(rig)):
        path = str(p.GetPath())
        if p.IsA(UsdPhysics.Joint):
            p.SetActive(False)
        elif p.IsA(UsdGeom.Imageable) and not any(
            path == b or path.startswith(b + "/") or b.startswith(path + "/")
            for b in kept
        ):
            UsdGeom.Imageable(p).MakeInvisible()
        if p and p.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(p).CreateRigidBodyEnabledAttr(False)
    for label, folder in [("Eye", old)] + (
        [("Side", Path(str(old) + "-side"))] if k == "open_the_laptop" else []
    ):
        eye = np.load(folder / "worker.npz")["ego"]
        f = json.loads((folder / "retarget.json").read_text())["ego_focal_mm"]
        cam = UsdGeom.Camera.Define(stage, "/World/Review" + label)
        write(cam.GetPrim(), eye[None])
        cam.CreateFocalLengthAttr(f)
        cam.CreateHorizontalApertureAttr(36)
        cam.CreateVerticalApertureAttr(20.25)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.025, 8))
    stage.GetRootLayer().Save()
    (out / "prep.json").write_text(
        json.dumps(
            dict(frames=n, source=str(source), family=family, arm_fk_max_m_deg=err),
            indent=2,
        )
    )


if __name__ == "__main__":
    for row in json.loads((HERE / "jobs.json").read_text()):
        make(row)
