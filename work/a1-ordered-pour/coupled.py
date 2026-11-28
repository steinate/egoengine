"""Rigidly supported finger pads with bounded compression and a passive object.

All contact sites have the prescribed Worker motion. The controller changes only
pad indentation along each skin normal and reads measured contact pressure.
"""
import sys,json,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,mujoco as mj
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from load_pads import vec,E
def verify(d):
    z=dict(np.load(d/'probe.npz'));s=dict(np.load(d/'sites.npz'));assert str(z['worker_sha256'])==str(s['worker_sha256']);T=z['T'];xyz=s['xyz'];norm=s['norm'];groups=s['digit'];count=np.bincount(groups,minlength=6);caps=np.array([18,15,10,10,8,6]);goal=.46*caps[groups]/count[groups];H=len(groups)
    X=ET.Element('mujoco');E(X,'compiler',inertiafromgeom='false');opt=E(X,'option',timestep=str(1/720),gravity='0 0 -9.81',integrator='implicitfast',cone='elliptic',iterations='65');E(opt,'flag',multiccd='enable')
    de=E(X,'default');E(de,'geom',condim='4',friction='.6 .002 .0003',solref='.015 1',solimp='.65 .93 .003')
    A=E(X,'asset');W=E(X,'worldbody');obj=E(W,'body',name='object',pos=vec(T[0,:3,3]),quat=vec(Rotation.from_matrix(T[0,:3,:3]).as_quat()[[3,0,1,2]]));E(obj,'freejoint');mom=[];vol=[]
    for k,v in z.items():
        if not k.startswith('obj_'):continue
        E(A,'mesh',name=k,vertex=vec(v));E(obj,'geom',name=k,type='mesh',mesh=k,contype='1',conaffinity='2');fac=v[ConvexHull(v).simplices];ref=v.mean(0);vol.extend(abs(((fac[:,0]-ref)*np.cross(fac[:,1]-ref,fac[:,2]-ref)).sum(1))/6);mom.extend((fac.sum(1)+ref)/4)
    center=np.average(mom,axis=0,weights=vol);span=np.ptp(np.concatenate([v for k,v in z.items() if k.startswith('obj_')]),axis=0);E(obj,'inertial',mass='.25',pos=vec(center),diaginertia=vec(.25/12*((span**2).sum()-span**2)))
    for i,p in enumerate(xyz[0]):
        body=E(W,'body',name='site'+str(i),mocap='true',pos=vec(p));E(body,'geom',name='p'+str(i),type='sphere',size='.005',contype='2',conaffinity='1')
    m=mj.MjModel.from_xml_string(ET.tostring(X,encoding='unicode'));data=mj.MjData(m);start=data.qpos[:7].copy();indent=np.zeros(H);forces=np.zeros(H);first=m.geom('p0').id;dp=[];angle=[];touch=[];max_group=np.zeros(6);all_load=[]
    for f in range(-10,len(T)):
        j=max(f,0);j2=min(len(T)-1,j+1);touched=False;peak=np.zeros(6)
        for i in range(24):
            t=i/24 if f>=0 else 0.;P=(1-t)*xyz[j]+t*xyz[j2];nn=(1-t)*norm[j]+t*norm[j2];nn/=np.linalg.norm(nn,axis=1,keepdims=True)
            # Pressure control is restricted to the compliance of a 5 mm pad.
            indent=np.clip(indent+np.clip((goal-forces)*.022,-.04,.02)/720,-.001,.0035)
            data.mocap_pos[:]=P-nn*indent[:,None];mj.mj_forward(m,data)
            if i==0 and f>=0:
                dp.append(float(np.linalg.norm(data.xpos[1]-T[j,:3,3])*1000));angle.append(float(np.rad2deg(Rotation.from_matrix(T[j,:3,:3].T@data.xmat[1].reshape(3,3)).magnitude())))
            current=np.zeros(H)
            for a in range(data.ncon):
                c=data.contact[a];v=max(c.geom[0],c.geom[1])-first
                if 0<=v<H:
                    force=np.zeros(6);mj.mj_contactForce(m,data,a,force);current[v]+=max(0,force[0])
            forces+=.23*(current-forces);loads=np.bincount(groups,weights=current,minlength=6);peak=np.maximum(peak,loads);touched |= current.sum()>.08
            mj.mj_step(m,data)
            if f<0:data.qpos[:7]=start;data.qvel[:6]=0
        if f>=0:
            touch.append(touched);all_load.append(peak);max_group=np.maximum(max_group,peak)
    out=dict(worker_sha256=str(z['worker_sha256']),frames=len(T),hold_contact_frames=int(sum(touch)),max_error_mm=round(max(dp),2),max_angle_deg=round(max(angle),2),peak_group_force_N=max_group.round(2).tolist(),p99_group_force_N=np.percentile(all_load,99,axis=0).round(2).tolist(),mass_kg=.25,mu=.6,max_indent_mm=3.5,force_caps_N=caps.tolist(),passed=bool(max(dp)<25 and max(angle)<20 and np.mean(touch)>.95 and np.all(max_group<=caps)),protocol='Worker-driven coupled pad centres, load-dependent indentation only; 10 supported setup frames, free vessel for all measured frames.')
    (d/'coupled_load.json').write_text(json.dumps(out,indent=2));print(d.name,out,flush=True)
if __name__=='__main__':
    for p in sys.argv[1:]:verify(Path(p))
