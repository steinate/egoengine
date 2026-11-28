"""Fit a fixed, roll-free frontal inspection camera to the published Worker trajectory."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

run = Path.cwd()
root = run / "a1-front-review"
registry = run / "a1-slim/published"
sys.path.insert(0, str(run / "a1-joint-replan/code"))
from joints import Rig, write


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(vector):
    return vector / np.linalg.norm(vector)


def prepare(key, expected, rig):
    task = registry / key
    config = read(task / "config.json")
    source = config["views"][config["default_view"]]
    worker = task / "worker.npz"
    assert digest(worker) == expected == config["motion"]["sha256"]
    camera = task / "views" / config["default_view"] / "extrinsics.npz"
    assert digest(camera) == source["camera_sha256"]
    with np.load(worker) as motion:
        poses = rig.fk(motion["local"], motion["world_transform"])[:, :, :3, 3]
    with np.load(camera) as z:
        calibration = dict(z)
    n = len(poses)
    assert n == source["frames"] == len(calibration["timestamp_s"])
    def joint(name):
        return poses[:, rig.idx(name)]
    up = np.array([0., 0., 1.])
    across = joint("R_Upperarm")[0] - joint("L_Upperarm")[0]
    forward = normalized(np.cross(up, across))
    eye = (joint("R_Eye") + joint("L_Eye")) / 2
    finger_ids = [i for i, name in enumerate(rig.names) if any(t in name for t in ("Thumb","Index","Mid","Ring","Pinky")) and "Toe" not in name]
    hands = poses[:, finger_ids].reshape(-1,3)
    head = eye + [0., 0., .13]
    shoulder = (joint("L_Upperarm")[0] + joint("R_Upperarm")[0])/2
    target = shoulder + .24*forward
    target[2] = (head[:,2].max() + min(np.quantile(hands[:,2], .05),shoulder[2]-.30)) / 2
    # The full mesh is drawn; primary framing covers the head, elbows, table workspace and both hands.
    ext = [hands, head, joint("L_Forearm"),joint("R_Forearm"),joint("L_Upperarm"),joint("R_Upperarm")]
    lateral = normalized(np.cross(forward,up))
    table = target + .11*forward
    table[2] = np.quantile(hands[:,2],.15) - .045
    ext.append(np.array([table+a*lateral+b*forward for a in (-.48,.48) for b in (-.23,.30)]))
    points = np.concatenate(ext)
    pitch = 28 if any(s in key for s in ("microwave","storagefurniture","laptop","box","garbage","dustbin")) else 20
    radians = np.deg2rad(pitch)
    ray = -forward*np.cos(radians)-up*np.sin(radians)
    right = normalized(np.cross(ray,up))
    basis = np.column_stack((right,np.cross(ray,right),ray))
    eye_pos = target - 1.85*ray
    proj = (points-eye_pos)@basis
    slopes = proj[:,:2]/proj[:,2:]
    low,high = slopes.min(axis=0),slopes.max(axis=0)
    f = min(582/(high[0]-low[0]),304/(high[1]-low[1]),720)
    cx,cy = np.array([320.,180.])-f*(low+high)/2
    # Translate the optical axis to center the safe rectangle, then use a symmetric sensor.
    eye_pos = eye_pos + basis[:,:2]@((np.array([320.,180.])-[cx,cy])*1.85/f)
    proj = (points-eye_pos)@basis
    slopes=proj[:,:2]/proj[:,2:]
    f=min(289/max(abs(slopes[:,0])),149/max(abs(slopes[:,1])),720)
    K=np.array([f,f,320.,180.])
    transform=np.eye(4);transform[:3,:3]=basis;transform[:3,3]=eye_pos
    cv=np.repeat(transform[None],n,axis=0)
    calibration.update(K_fx_fy_cx_cy=np.tile(K,(n,1)), T_world_from_camera_cv=cv,T_camera_cv_from_world=np.linalg.inv(cv),T_world_from_camera_usd=cv@np.diag([1,-1,-1,1]))
    dr=root/"front"/key; dr.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dr/"extrinsics.npz",**calibration)
    m=source["input"].copy()
    for field in ("ego_mesh","sleeve_start","worker_guard"):
        m.pop(field,None)
    if "worker_guard" in source["input"]:
        m["front_surface"]={k:source["input"][k] for k in ("worker_guard","ego_mesh","sleeve_start") if k in source["input"]}
    m.update(worker=str(worker),worker_sha256=expected,view="front",full_body=True,camera_motion_m=0.,camera_source="Fixed frontal camera across the workspace",first_camera_to_world_cv=transform.tolist(),K=K.tolist(),convention="OpenCV optical axes (+X right, +Y down, +Z forward) to scene world; translation in metres",crosscheck={})
    write(dr/"input.json",m)
    write(dr/"framing.json",dict(worker_sha256=expected,source_camera_sha256=source["camera_sha256"],frames=n,pitch_deg=pitch,roll_deg=0,front_alignment=float((-ray[:2]/np.linalg.norm(ray[:2]))@forward[:2]),subject="head, elbows, hands and table workspace",min_depth_m=float(proj[:,2].min()),pixel_bounds=(slopes*K[:2]+K[2:]).min(0).tolist()+(slopes*K[:2]+K[2:]).max(0).tolist()))


if __name__ == "__main__":
    rig=Rig(run)
    expected=read(root/"expected.json")
    assert len(expected)==90
    for key,sha in expected.items():
        prepare(key,sha,rig)
    print("Prepared",len(expected),"fixed frontal views",flush=True)
