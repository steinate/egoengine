"""Prepare identical-rule candidate grasps; source episodes are read-only.

Run with the existing Torch/scipy environment. No Isaac or USD imports needed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from geometry import Skin, field_data, fk
from grasp_fit import fit


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    rule = json.loads((here / 'rule.json').read_text())
    run, output = args.run, args.output
    source = run / 'a1-generic-parcel'
    rigpath = run / 'human41/output/worker-mocap-prior.npz'
    rig = np.load(rigpath)
    names = [str(x).split('/')[-1] for x in rig['names']]
    rest, parents = rig['rest'], rig['parents']
    refpath = source / 'reference/worker.npz'
    ref = np.load(refpath)
    event = json.loads((source / 'reference/task.json').read_text())['events'][0]
    field = run / 'a1-hoi-quality/pick_the_package_on_conveyor/objects/package_0/field.npz'
    refT, _ = field_data(field)
    g = fk(ref['local'], parents, ref['world_transform'])
    w = names.index('L_Hand')
    frames = np.arange(event['start'], event['end_exclusive'])
    rel = np.linalg.inv(refT[frames]) @ g[frames, w]
    score = np.linalg.norm(rel[:, :3, 3] - np.median(rel[:, :3, 3], axis=0), axis=1)
    score[frames < event['start'] + .3 * len(frames)] = np.inf
    donor = int(frames[np.argmin(score)])
    H = np.linalg.inv(refT[donor]) @ g[donor, w]
    sk = Skin(run / 'a1-slender-grip/skin-L.npz', rig, 'L')
    base = ref['local'][0].copy()
    for name in ('Hip','Waist','Spine01','Spine02','L_Clavicle','R_Clavicle','NeckTwist01','NeckTwist02','Head'):
        if name in names:
            base[names.index(name), :3, :3] = rest[names.index(name), :3, :3]
    for side in ('L','R'):
        j = names.index(side + '_Forearm')
        base[j, :3, :3] = rest[j, :3, :3] @ Rotation.from_rotvec([np.deg2rad(20),0,0]).as_matrix()
    for ep in rule['episodes']:
        start = time.monotonic()
        src = source / rule['task'] / ep
        out = output / ep
        out.mkdir(parents=True, exist_ok=True)
        z = np.load(src / 'trajectory.npz')
        assert np.allclose(z['package_0/scale'], 1), 'Unsupported scale; no silent hand stretching'
        close = int(np.flatnonzero(z['states.left_gripper.position'].ravel() < rule['gripper_threshold_m'])[0])
        obj = np.eye(4)
        obj[:3, :3] = Rotation.from_quat(z['package_0/orientation'][close][[1,2,3,0]]).as_matrix()
        obj[:3, 3] = z['package_0/translation'][close]
        contact = json.loads((src / 'robot-contact.json').read_text())
        center = np.array(contact['center_object_local_m']) * 1000
        # A grasp cache is keyed by geometry/reference/robot patch, not episode name
        # or arm-IK weights. Changing the whole-arm solver does not refit the hand.
        key = hashlib.sha256()
        for file in (here/'grasp_fit.py', here/'geometry.py', rigpath, refpath, field):
            key.update(sha(file).encode())
        for array in (center,obj,ref['local'][donor],g[donor],refT[donor],H):
            key.update(np.ascontiguousarray(array).tobytes())
        cache = output.parent/'grasp-cache'/(key.hexdigest()+'.json')
        if cache.exists():
            saved=json.loads(cache.read_text())
            candidates=[dict(H=np.array(c['H']),grip=np.array(c['grip']),diagnostic=c['diagnostic']) for c in saved['candidates']]
            diagnostics=saved['diagnostics']
        else:
            candidates, diagnostics = fit(rig, sk, ref['local'][donor], g[donor], refT[donor], H, field, center, obj)
            cache.parent.mkdir(parents=True,exist_ok=True)
            cache.write_text(json.dumps(dict(candidates=[dict(H=c['H'].tolist(),grip=c['grip'].tolist(),diagnostic=c['diagnostic']) for c in candidates],diagnostics=diagnostics)))
        if not candidates:
            raise RuntimeError(f'{ep}: no contact-feasible candidate at robot region')
        np.savez_compressed(out / 'prepared.npz', rest=rest, parents=parents, names=rig['names'], base=base,
                            world=ref['world_transform'], H=np.stack([c['H'] for c in candidates]),
                            grip=np.stack([c['grip'] for c in candidates]), open_hand=ref['local'][0],
                            candidates=np.array([c['diagnostic']['seed'] for c in candidates]))
        manifest = dict(episode=ep, source=str(src), rule_sha256=sha(here/'rule.json'),
                        trajectory_sha256=sha(src/'trajectory.npz'), stage_sha256=sha(src/'replay.usdc'),
                        reference_sha256=sha(refpath), rig_sha256=sha(rigpath), field_sha256=sha(field),
                        donor_frame=donor, contact=contact, candidates=diagnostics,
                        scene=json.loads((src/'scene-constraints.json').read_text()),
                        prepared_sha256=sha(out/'prepared.npz'), prepare_seconds=time.monotonic()-start)
        (out/'prepared.json').write_text(json.dumps(manifest, indent=2))
        print(ep, 'prepared', len(candidates), 'seconds', time.monotonic()-start, flush=True)


if __name__ == '__main__':
    main()
