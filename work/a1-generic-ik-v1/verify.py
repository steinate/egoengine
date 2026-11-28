"""Independent all-frame checks against native skin and immutable episode inputs."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from geometry import Skin, field_data, fk, hits


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(run, root, ep):
    p=root/ep;out=p/'human';config=json.loads((out/'config.json').read_text())
    meta=json.loads((p/'prepared.json').read_text());src=Path(meta['source']);z=np.load(src/'trajectory.npz')
    assert sha(src/'trajectory.npz')==meta['trajectory_sha256']==config['trajectory_sha256']
    assert sha(src/'replay.usdc')==meta['stage_sha256']==config['stage_sha256']
    assert sha(out/'worker.npz')==config['worker_sha256']
    worker=np.load(out/'worker.npz');rig=np.load(p/'prepared.npz');n=len(worker['local'])
    names=[s.split('/')[-1] for s in rig['names']]
    assert np.array_equal(worker['source_frame'],z['frame_index'])
    assert np.array_equal(worker['time'],z['published_timestamp_s'])
    camera=np.load(out/'ego/extrinsics.npz')
    assert np.array_equal(camera['T_world_from_camera_usd'],z['camera2env_head'])
    assert np.array_equal(camera['timestamp_s'],z['published_timestamp_s'])
    info=json.loads((src/'episode.json').read_text())
    K=np.diag([640/info['raw_head']['width'],360/info['raw_head']['height'],1.])@z['K_head']
    assert np.allclose(camera['K_fx_fy_cx_cy'],[K[0,0],K[1,1],K[0,2],K[1,2]],atol=1e-10)
    g=fk(worker['local'],rig['parents'],worker['world_transform'])
    root_index=int(np.flatnonzero(rig['parents']<0)[0])
    assert np.allclose(worker['local'][:,root_index],worker['local'][0,root_index])
    assert np.allclose(worker['local'][:,:,:3,3],rig['base'][:,:3,3],atol=1e-6)
    model=mujoco.MjModel.from_xml_path(str(out/'ik-model.xml'));data=mujoco.MjData(model)
    params=np.load(out/'ik-parameters.npz')['q'];clearances=[]
    for f,q in enumerate(params):
        data.mocap_pos[0]=z['camera2env_head'][f,:3,3]
        data.qpos[:]=q;mujoco.mj_forward(model,data)
        clearances.append(min(mujoco.mj_geomDistance(model,data,model.geom(a).id,model.geom(b).id,1.,None)
                              for a,b in [(a,b) for a in ('forearm_geom','wrist_geom') for b in ('torso','belt')]+[(a,'camera_guard') for a in ('upper_arm','forearm_geom','wrist_geom')]))
    field=run/'a1-hoi-quality/pick_the_package_on_conveyor/objects/package_0/field.npz';_,sdf=field_data(field)
    sk=Skin(run/'a1-slender-grip/skin-L.npz',rig,'L');cross=[];penetration=[];table=[]
    rotations=Rotation.from_quat(z['package_0/orientation'][:,[1,2,3,0]]).as_matrix()
    lo,hi=np.array(meta['scene']['support_bounds']);hold=config['events']['contact_established_by']
    for f in range(n):
        vertices=sk.points(g[f]);local=(vertices-z['package_0/translation'][f]*1000)@rotations[f]
        ds=sdf(local);penetration.append(max(0.,-float(ds.min())))
        xyz=vertices*.001;boxq=abs(xyz-(lo+hi)/2)-(hi-lo)/2
        boxsd=np.linalg.norm(np.maximum(boxq,0),axis=1)+np.minimum(boxq.max(1),0)
        table.append(max(0.,-float(boxsd.min()))*1000)
        count=sum(hits(vertices[a],vertices[b]) for i,a in enumerate(sk.faces) for b in sk.faces[i+1:])
        if count:cross.append({'frame':f,'triangle_intersections':count})
    report=dict(episode=ep,worker_sha256=config['worker_sha256'],frames=n,
                source_trajectory_unchanged=True,source_scene_unchanged=True,official_camera_exact=True,
                time_axis_exact=True,bone_lengths_preserved=True,body_root_constant=True,
                proxy_clearance_min_mm=float(min(clearances)*1000),proxy_collision_frames=np.flatnonzero(np.array(clearances)<-.001).tolist(),
                hand_object_penetration_all_frames_max_mm=max(penetration),hand_object_penetration_hold_max_mm=max(penetration[hold:]),
                hand_belt_penetration_max_mm=max(table),finger_cross_frames=cross,
                coarse_solver_pass=config['qa']['passed_geometry_subset'],visual_review='pending',dynamic_physics='not_required_not_tested')
    report['geometry_pass']=report['coarse_solver_pass'] and not cross and min(clearances)>=-.001 and max(table)<=4 and max(penetration)<=4
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print(ep,json.dumps({k:v for k,v in report.items() if not isinstance(v,list)}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();rules=json.loads(Path(__file__).with_name('rule.json').read_text())
    for ep in rules['episodes']:verify(a.run,a.output,ep)
