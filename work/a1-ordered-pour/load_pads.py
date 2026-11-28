"""Force-limited, compliant skin patches. The object has a free joint and no actuator."""
from pathlib import Path
import sys,json,numpy as np,mujoco as mj,xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
E=ET.SubElement
def vec(v):return ' '.join(f'{n:.9g}' for n in np.ravel(v))
def simulate(d):
    z=dict(np.load(d/'probe.npz'));s=dict(np.load(d/'sites.npz'));assert str(s['worker_sha256'])==str(z['worker_sha256']);T=z['T'];N=len(T);mt=.25;radius=.005;mu=.6
    X=ET.Element('mujoco');E(X,'compiler',inertiafromgeom='false');o=E(X,'option',timestep=str(1/720),gravity='0 0 -9.81',integrator='implicitfast',cone='elliptic',iterations='60');E(o,'flag',multiccd='enable')
    de=E(X,'default');E(de,'geom',friction='.6 .002 .0005',condim='6',solref='.006 1',solimp='.88 .97 .0015')
    A=E(X,'asset');W=E(X,'worldbody');B=E(W,'body',name='vessel',pos=vec(T[0,:3,3]),quat=vec(Rotation.from_matrix(T[0,:3,:3]).as_quat()[[3,0,1,2]]));E(B,'freejoint')
    volume=[];mom=[]
    for k,v in z.items():
        if not k.startswith('obj_'):continue
        E(A,'mesh',name=k,vertex=vec(v));E(B,'geom',type='mesh',mesh=k,contype='1',conaffinity='2');fac=v[ConvexHull(v).simplices];ref=v.mean(0);vol=abs(((fac[:,0]-ref)*np.cross(fac[:,1]-ref,fac[:,2]-ref)).sum(1))/6;volume.extend(vol);mom.extend((fac.sum(1)+ref)/4)
    com=np.average(mom,weights=volume,axis=0);span=np.ptp(np.concatenate([v for k,v in z.items() if k.startswith('obj_')]),axis=0);inertia=mt/12*((span**2).sum()-span**2);E(B,'inertial',mass=str(mt),pos=vec(com),diaginertia=vec(inertia))
    traj=s['xyz'];norm=s['norm'];groups=s['digit'];H=len(groups);nshape=len(np.unique(groups));cap=np.array([17,14,10,10,8,7]);counts=np.bincount(groups,minlength=6);percap=cap[groups]/counts[groups];limits=percap[:,None];eye=np.eye(3)
    for j,p in enumerate(traj[0]):
        b=E(W,'body',name='pad'+str(j),pos=vec(p),gravcomp='1')
        for ax in eye:E(b,'joint',type='slide',axis=vec(ax))
        E(b,'inertial',mass='.004',diaginertia='.000001 .000001 .000001',pos='0 0 0');E(b,'geom',type='sphere',size=str(radius),contype='2',conaffinity='1')
    m=mj.MjModel.from_xml_string(ET.tostring(X,encoding='unicode'));data=mj.MjData(m);ids=np.arange(2,2+H)
    goal=T[:,:3,:3]@com+T[:,:3,3];gc=np.gradient(goal,axis=0)*30;vpad=np.gradient(traj,axis=0)*30
    # Feed-forward internal grip pressure, plus a bounded wrench distributed to pads.
    # The object receives forces only via the simulator's contact solver.
    sphere_cp=traj-norm*radius;lever=sphere_cp-goal[:,None];theta=np.arange(8)*np.pi/4;pressures=[];inverses=[]
    feasible=0
    for f in range(N):
        n=-norm[f];axis=eye[np.argmin(abs(n),axis=1)];u=np.cross(n,axis);u/=np.linalg.norm(u,axis=1,keepdims=True);w=np.cross(n,u);rays=n[:,None]+mu*(u[:,None]*np.cos(theta)[None,:,None]+w[:,None]*np.sin(theta)[None,:,None]);eq=np.concatenate([rays,np.cross(lever[f,:,None],rays)/.05],axis=2).reshape(-1,6).T;ub=np.stack([np.repeat(groups==j,8) for j in range(6)]).astype(float);minimum=np.minimum(cap*.45,np.where(counts>0,[6,5,3,3,2,1.5],0))
        site_bounds=np.repeat(np.eye(H),8,axis=1); lower_site=np.minimum(percap*.3,minimum[groups]/counts[groups]);
        sol=linprog(np.ones(H*8),A_ub=np.r_[ub, -ub,site_bounds,-site_bounds],b_ub=np.r_[cap,-minimum,percap*.92,-lower_site],A_eq=eq,b_eq=[0,0,mt*9.81,0,0,0],bounds=(0,None),method='highs')
        feasible+=int(sol.success)
        preload=n*lower_site[:,None] if not sol.success else (rays*sol.x.reshape(H,8,1)).sum(1)
        # Keep a distributed normal preload if a patch has only marginal force closure.
        pressures.append(preload);Z=np.concatenate([np.repeat(eye[None],H,axis=0),np.cross(lever[f,:,None],eye).transpose(0,2,1)/.05],1).transpose(1,0,2).reshape(6,-1);inverses.append(Z.T@np.linalg.inv(Z@Z.T+.04*np.eye(6)))
    start=data.qpos[:7].copy();hits=[];pos=[];angles=[];peak=0;omega=np.zeros(6)
    for f in range(-8,N):
        j=max(0,f);n1=min(N-1,j+1);touch=False
        for i in range(24):
            mj.mj_forward(m,data);v=vpad[j] if f>=0 else np.zeros_like(vpad[j]);tip=traj[j]+(traj[n1]-traj[j])*(i/24 if f>=0 else 0);p=data.xpos[ids];nn=-norm[j];er=tip-p;dv=v-data.qvel[6:].reshape(H,3);en=(er*nn).sum(1,keepdims=True)*nn;vn=(dv*nn).sum(1,keepdims=True)*nn
            gr=data.xmat[1].reshape(3,3);now=gr@com+data.xpos[1];mj.mj_objectVelocity(m,data,mj.mjtObj.mjOBJ_BODY,1,omega,0);ang=Rotation.from_matrix(T[j,:3,:3]@gr.T).as_rotvec()
            correction=np.r_[90*(goal[j]-now)+2*(gc[j]-omega[3:]),(.42*ang-.009*omega[:3])/.05];feed=pressures[j]+(inverses[j]@correction).reshape(H,3);normal=(feed*nn).sum(1,keepdims=True);tangent=feed-normal*nn;normal=np.clip(normal,.12,limits);tangent/=np.maximum(1,np.linalg.norm(tangent,axis=1,keepdims=True)/(.6*normal))
            cmd=(1600*(er-en)+430*en+4.4*(dv-vn)+2.1*vn)+(normal*nn+tangent)*min(1,(f+8+i/24)/4);cmd/=np.maximum(1,np.linalg.norm(cmd,axis=1,keepdims=True)/limits)
            data.xfrc_applied[ids,:3]=cmd
            if i==0 and f>=0:pos.append(np.linalg.norm(data.xpos[1]-T[j,:3,3])*1000);angles.append(np.rad2deg(np.linalg.norm(ang)))
            for ci in range(data.ncon):
                force=np.zeros(6);mj.mj_contactForce(m,data,ci,force);touch|=force[0]>.025;peak=max(peak,force[0])
            mj.mj_step(m,data)
            if f<0:data.qpos[:7]=start;data.qvel[:6]=0
        if f>=0:hits.append(touch)
    result=dict(worker_sha256=str(z['worker_sha256']),frames=N,balanced_preload_frames=feasible,contact_frames=sum(map(int,hits)),max_translation_error_mm=round(float(max(pos)),2),max_rotation_error_deg=round(float(max(angles)),2),max_single_contact_N=round(float(peak),2),passed=bool(max(pos)<25 and max(angles)<20 and np.mean(hits)>.95 and peak<20),group_force_caps_N=cap.tolist(),mass_kg=mt,friction=mu,setup='supported startup for 8 frames, free through measured hold; contact sites actuated, no force applied to object')
    (d/'pad_load.json').write_text(json.dumps(result,indent=2));print(d.name,result,flush=True)
if __name__=='__main__':
    for d in sys.argv[1:]:simulate(Path(d))
