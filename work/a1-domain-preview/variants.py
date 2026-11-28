"""Reproducible, episode-constant visual augmentation of registered A1 replay episodes."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

HOLD_WINDOWS = {
    'hang_the_cup_on_rack_left_arm': ('l', 114, 329),
    'insert_the_markpen_in_penholder_right_arm': ('r', 217, 499),
}
TASKS = tuple(HOLD_WINDOWS)
LIBRARIES = {
    'table': ['table_textures/1001.png', 'table_textures/115.png', 'table_textures/65.png', 'table_textures/10.png'],
    'wall': ['background_textures/503.png', 'background_textures/504.png', 'background_textures/505.png'],
    'floor': ['floor_textures/0.png', 'floor_textures/101.png', 'floor_textures/103.png'],
    'hdr': ['envmap_lib/studio_small_03_1k.hdr', 'envmap_lib/empty_workshop_1k.hdr', 'envmap_lib/art_studio_1k.hdr'],
    'person': ['carla','eric'],
}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def rotation(axis, degrees):
    angle = np.deg2rad(degrees); x,y,z = axis
    cross = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3) + np.sin(angle)*cross + (1-np.cos(angle))*(cross@cross)

def create(root, library, seed, task, destination=None, hold_window=None):
    rng = random.Random(seed)
    choices = {k: rng.choice(pool) for k,pool in LIBRARIES.items()}
    person = choices.pop('person')
    run = root.parent
    source = run/'a1-renderpeople-sample/preview'/person/task
    m = json.loads((source/'input.json').read_text())
    pose = (source/'pose.npz').resolve()
    grasp = None
    approved = run/'a1-marker-tripod'/'approved'/person/task
    if (approved/'grasp.json').is_file():
        grasp = json.loads((approved/'grasp.json').read_text())
        if grasp['source_pose_sha256'] != digest(pose) or grasp['task'] != task:
            raise ValueError('Grasp refinement and baseline episode differ')
        pose = (approved/'pose.npz').resolve()
        if grasp['pose_sha256'] != digest(pose):
            raise ValueError('Grasp refinement checksum differs')
        m['renderpeople']['pose_sha256'] = grasp['pose_sha256']
        m['grasp_refinement'] = grasp
    assets = {k: {'path':str(library/name),'sha256':digest(library/name)} for k,name in choices.items()}
    original = source/'extrinsics.npz'
    with np.load(original) as archive:
        cal = dict(archive)
    official = cal['T_world_from_camera_cv']
    # These offsets are in the official optical frame, once per episode. No hand tracking.
    from visibility import native_tips, coverage
    side, start, end = hold_window if hold_window is not None else HOLD_WINDOWS[task]
    if not 0 <= start < end <= len(official):
        raise ValueError(f'Hold window outside {task} timeline')
    if m['key'] != task or m['frames'] != len(official):
        raise ValueError(f'Baseline metadata mismatch: {task}')
    hold = slice(start,end)
    tips = native_tips(np.load(root/'assets'/person/'rig.npz'),np.load(pose)['matrices'][hold],side)
    def score(delta):
        return coverage(tips,np.linalg.inv(official[hold]@delta),cal['K_fx_fy_cx_cy'][hold])
    baseline_score = score(np.eye(4))
    camera_rng = random.Random(f'camera-{seed}')
    candidates = []
    for _ in range(48):
        direction = np.array([camera_rng.gauss(0,1) for _ in range(3)])
        offset = direction / np.linalg.norm(direction) * camera_rng.uniform(.008,.02)
        yaw, pitch = camera_rng.uniform(-2,2), camera_rng.uniform(-1.5,1.5)
        delta = np.eye(4)
        delta[:3,3] = offset
        delta[:3,:3] = rotation([0,1,0],yaw) @ rotation([1,0,0],pitch)
        candidates.append((score(delta),delta,yaw,pitch))
    chosen, delta, yaw, pitch = max(candidates,key=lambda item:item[0])
    if chosen < baseline_score:
        chosen, delta, yaw, pitch = baseline_score, np.eye(4), 0., 0.
    locked = grasp.get('review_cameras',{}).get(str(seed)) if grasp else None
    if locked:
        if locked['source_camera_sha256'] != digest(original):
            raise ValueError('Review camera calibration changed')
        delta = np.asarray(locked['optical_delta'])
        yaw,pitch = locked['yaw_deg'],locked['pitch_deg']
        chosen = score(delta)
    offset = delta[:3,3]
    aug = official @ delta
    cal.update(T_world_from_camera_cv=aug,T_camera_cv_from_world=np.linalg.inv(aug),
               T_world_from_camera_usd=aug@np.diag([1.,-1.,-1.,1.]))
    dst = destination if destination is not None else root/f'seed-{seed}'/task
    dst.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dst/'extrinsics.npz',**cal)
    target = dst/'pose.npz'
    if target.is_symlink() and target.resolve()!=pose:
        replacement=dst/'pose.next'
        replacement.unlink(missing_ok=True)
        replacement.symlink_to(pose)
        replacement.replace(target)
    elif not target.exists():
        target.symlink_to(pose)
    assert digest(target)==m['renderpeople']['pose_sha256']
    m['domain'] = dict(seed=seed, person=person, assets=assets, source_camera_sha256=digest(original),
        optical_delta=delta.tolist(), offset_mm=(1000*offset).tolist(),yaw_deg=yaw,pitch_deg=pitch,
        camera_candidates=48,base_hold_coverage=baseline_score,aug_hold_coverage=chosen,hold_frames=[start,end],roll_delta_deg=0,intrinsics_changed=False, source_motion_sha256=digest(Path(m['layout'])/'motion.npz'),
        hdr_intensity=rng.uniform(4000,7000), hdr_yaw_deg=rng.uniform(0,180),
        hdr_exposure=-2.5,scene_code_sha256=digest(root/'scene_variation.py'),
        renderer_sha256=digest(root/'render.py'), baseline_input=str(source/'input.json'))
    m['camera_source']='Augmented official camera. Delta is recorded in domain.optical_delta.'
    m['first_camera_to_world_cv']=aug[0].tolist()
    (dst/'input.json').write_text(json.dumps(m,ensure_ascii=False,indent=2))
    return m

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',required=True)
    parser.add_argument('--library',type=Path,default=Path('/sim-oss/myData-A1/sim/official_sim_assets'))
    a=parser.parse_args()
    for seed in a.seeds:
        for task in TASKS:create(Path(__file__).resolve().parent,a.library,seed,task)
