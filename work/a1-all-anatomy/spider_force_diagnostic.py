"""Inspect bounded actuator/contact forces in an unchanged zero-residual rollout."""
import json
import os
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'spider-cpu-env'),str(root/'spider-cpu-official')]
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import torch
import mujoco as mj
from spider.config import Config
from spider.simulators import cpu

torch.set_num_threads(1)
p=Path(sys.argv[1]);cfg=Config(model_path=str(p/'scene.xml'),data_path=str(p/'scene.npz'),device='cpu',num_samples=1)
env=cpu.setup_env(cfg,num_threads=1);m=env.mj_model;d=mj.MjData(m)
zero=torch.zeros((1,env.nu));rows=[]
for frame in range(min(180,env.num_frames)):
    cpu.step_env(cfg,env,zero)
    if frame not in [35,80,110,135,145,160,179]:continue
    d.qpos[:]=env.qpos[0];d.qvel[:]=env.qvel[0];d.ctrl[:]=env.ctrl[0];d.qfrc_applied[:]=env.qfrc[0]
    mj.mj_forward(m,d)
    contacts=[]
    for i in range(d.ncon):
        con=d.contact[i];force=np.zeros(6);mj.mj_contactForce(m,d,i,force)
        if force[0]<.02:continue
        contacts.append(dict(pair=[m.geom(g).name for g in [con.geom1,con.geom2]],
                             force=force.tolist(),depth_mm=float(-con.dist*1000)))
    error=[]
    for j in range(m.njnt):
        if m.jnt_type[j]!=mj.mjtJoint.mjJNT_HINGE:continue
        a=int(m.jnt_qposadr[j]);v=int(m.jnt_dofadr[j])
        error.append(dict(joint=m.joint(j).name,error_deg=float(np.rad2deg(env.qpos[0,a]-env.mj_qpos_ref[frame,a])),
                          actuator_torque_Nm=float(d.qfrc_actuator[v])))
    obj=int(env.scene['object_body'][0]) if 'object_body' in env.scene else int(env.trace_body[0])
    rows.append(dict(frame=frame,source_frame=int(env.scene['source_frames'][frame]),
                     object_position=env.xpos[0,obj].tolist(),contacts=contacts,
                     joint_error=sorted(error,key=lambda x:-abs(x['error_deg']))[:8]))
(p/'force-diagnostic.json').write_text(json.dumps(rows,indent=2))
for row in rows:
    print(json.dumps(dict(frame=row['source_frame'],contacts=sorted(row['contacts'],key=lambda x:-x['force'][0])[:6],joint_error=row['joint_error'][:3])),flush=True)
