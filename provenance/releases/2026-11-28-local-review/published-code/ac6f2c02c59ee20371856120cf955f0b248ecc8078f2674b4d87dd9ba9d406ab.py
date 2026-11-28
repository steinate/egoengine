"""Free rigid slice against five compliant distal pads, driven by the recorded Worker fingers."""
from passive import *
from wrench import allocate
import xml.etree.ElementTree as ET
import mujoco as mj
from scipy.spatial.transform import Rotation
from audit import field_data
E=ET.SubElement
def vec(v):return ' '.join(map(str,np.array(v).flatten()))
def measure(z,d,ev,h,side,preload,enable=True,g_override=None,whole_hold=False,feedback=False,control=None):
    b=ev['contact_frame'];nframes=(len(z['local'])-b if whole_hold else 75);T,sd=field_data(d/'field.npz');T=T[b:b+nframes];obj=ev['object'];sk=Skin(A/'a1-slender-grip/a1-slender-grip'/('skin-'+side+'.npz'),h,side)
    g=g_override if g_override is not None else fk(z['local'][b:b+nframes],h['parents'],z['world_transform']);skin=sk.points(g[0]);axis=np.array(ev['thumb_face_normal']);skin_obj=(skin-T[0,:3,3]*1000)@T[0,:3,:3];mt=0.025 if obj=='cheese_0' else .035
    X=ET.Element('mujoco');E(X,'compiler',inertiafromgeom='false');opt=E(X,'option',timestep=str(1/720),gravity='0 0 -9.81',integrator='implicitfast',cone='elliptic',iterations='80');E(opt,'flag',multiccd='enable')
    D=E(X,'default');E(D,'geom',friction='.65 .003 .0015',condim='6',solref='.012 1',solimp='.85 .95 .002')
    asset=E(X,'asset');W=E(X,'worldbody');B=E(W,'body',name='slice',pos=vec(T[0,:3,3]),quat=vec(Rotation.from_matrix(T[0,:3,:3]).as_quat()[[3,0,1,2]]));E(B,'freejoint')
    points=np.unique(np.load(d/'tri.npz')['tri'].reshape(-1,3),axis=0);basis=np.linalg.svd(np.cov(points.T))[0];xy=points@basis[:,:2]
    # Partition both faces into columns so the collision hull follows the uneven food surface.
    origin=points.mean(0);size=np.ptp(points,axis=0)
    E(B,'inertial',mass=str(mt),pos=vec(origin),diaginertia=vec(mt/12*((size**2).sum()-size**2)))
    for cell,ids in enumerate(np.array_split(np.argsort(xy[:,0]),7)):
        for j,ii in enumerate(np.array_split(ids[np.argsort(xy[ids,1])],5)):
            p=points[ii]
            if len(p)<4 or np.linalg.matrix_rank(p-p.mean(0))<3:continue
            name='piece%d_%d'%(cell,j);E(asset,'mesh',name=name,vertex=vec(p[ConvexHull(p).vertices]));E(B,'geom',type='mesh',mesh=name,contype='1',conaffinity='2')
    traj=[];labels=[]
    for i,ids in enumerate(sk.tip):
        goals=np.array(ev['distal_targets_mm']);sgn=1 if i==0 else -1;normal=axis*sgn;dskin=sd(skin_obj[ids])
        grad=(sd(skin_obj[ids]+normal*.5)-sd(skin_obj[ids]-normal*.5))
        ii=ids[(grad>.4)&(abs(dskin)<3.5)]
        if not len(ii):raise RuntimeError('Missing pad '+DIGITS[i])
        nearest=ii[np.argsort(np.linalg.norm(skin_obj[ii]-goals[i],axis=1))[:8]];center=skin_obj[nearest].mean(0)
        # Radius from the fitted patch, center derived from skin; command compresses soft pad against the slice.
        # Use three real surface sites around each distal pad to support rolling moments.
        patch=skin_obj[ii];dist=np.linalg.norm(patch-center,axis=1);patch=patch[dist<=min(10,dist.min()+8)]
        q0=patch[np.argmin(np.linalg.norm(patch-center,axis=1))]
        q1=patch[np.argmax(np.linalg.norm(patch-q0,axis=1))]
        span=q1-q0;line=np.linalg.norm(np.cross(patch-q0,span),axis=1)/max(1e-8,np.linalg.norm(span))
        q2=patch[np.argmax(line)]
        for plant,surfacepoint in enumerate([q0,q1,q2]):
            rad=.006;point=T[0,:3,:3]@(surfacepoint*.001+normal*(rad-.0004))+T[0,:3,3]
            j=sk.names.index(side+'_'+DIGITS[i]+'3');q=g[0,j,:3,:3].T@(point-g[0,j,:3,3]);traj.append(g[:,j,:3,:3]@q+g[:,j,:3,3])
            if enable:
                body=E(W,'body',name=f'pad{i}_{plant}',pos=vec(point),gravcomp='1')
                for axis3 in np.eye(3):E(body,'joint',type='slide',axis=vec(axis3))
                E(body,'inertial',mass='.00267',diaginertia='.000001 .000001 .000001',pos='0 0 0')
                E(body,'geom',type='sphere',size=str(rad),contype='2',conaffinity='1',group='1')
    m=mj.MjModel.from_xml_string(ET.tostring(X,encoding='unicode'));data=mj.MjData(m);data.qvel[:3]=(T[1,:3,3]-T[0,:3,3])*30;mj.mj_forward(m,data);traj=np.stack(traj,1);centers=[];rots=[];force=[];touch=[]
    # Seat the pads while the slice is still supported. Release the object before measuring motion.
    normals=T[:,:3,:3]@axis
    if control is not None:
        # Infer the carried frame solely from the driven finger patches after release.
        centers0=traj.mean(1);cloud=traj-centers0[:,None]
        u,_,vh=np.linalg.svd(cloud[0].T@cloud);u[:,:,-1]*=np.linalg.det(u@vh)[:,None]
        transport=(u@vh).transpose(0,2,1)
        goal=np.tile(np.eye(4),(len(T),1,1))
        goal[:,:3,:3]=transport@T[0,:3,:3]
        goal[:,:3,3]=centers0+transport@(T[0,:3,3]-centers0[0])
        normals=goal[:,:3,:3]@axis
    strengths=np.repeat(np.array([-1,.28,.33,.25,.14]),3)/3
    if preload and enable:
        fg=[]
        checkpoints=np.unique(np.r_[np.arange(0,len(T),12),len(T)-1]) if feedback else np.array([0,len(T)//2,len(T)-1])
        for f in checkpoints:
            cp=traj[f].reshape(5,3,3).mean(1);planned=T if control is None else goal;com=planned[f,:3,:3]@origin+planned[f,:3,3]
            fg.append(allocate(cp,normals[f],com,np.array([0,0,mt*9.81]),preload))
        loads=np.stack([np.interp(np.arange(len(T)),checkpoints,y) for y in np.stack(fg).reshape(len(checkpoints),-1).T],1).reshape(len(T),5,3).repeat(3,axis=1)/3
    else:loads=np.zeros((len(T),15,3))
    def pad_servo(err,vel,n):
        # Tangential tracking resists slip; the normal axis yields as the pad seats against uneven bread.
        along=(err@n)[:,None]*n;vn=(vel@n)[:,None]*n
        stiffness=(1700*(err-along)+160*along)/3
        travel=np.maximum(0,np.linalg.norm(along,axis=1,keepdims=True)-.008)
        return stiffness+600*travel*along/np.maximum(np.linalg.norm(along,axis=1,keepdims=True),1.e-9)+(6.5*(vel-vn)+2.5*vn)/3
    if feedback and enable:
        # Use grasp slip relative to the wrist. The recorded object after release is used only for scoring.
        if control is None:
            j=sk.names.index(side+'_Hand');goal=g[:,j]@np.linalg.inv(g[0,j])@T[0]
        goal_com=(goal[:,:3,:3]@origin)+goal[:,:3,3];cv=np.gradient(goal_com,1/30,axis=0)
        if control is not None:
            omega=Rotation.from_matrix(goal[1:,:3,:3]@goal[:-1,:3,:3].transpose(0,2,1)).as_rotvec()*30
            omega=np.vstack((omega,omega[-1]))
            acceleration=np.gradient(cv,1/30,axis=0)
        allocations=[]
        for fr in range(len(T)):
            lev=traj[fr].reshape(5,3,3).mean(1)-goal_com[fr]
            mat=np.zeros((6,15))
            for i,arm in enumerate(lev):
                mat[:3,3*i:3*i+3]=np.eye(3)
                mat[3:,3*i:3*i+3]=np.cross(arm,np.eye(3)).T/.05
            allocations.append(mat.T@np.linalg.inv(mat@mat.T+.03*np.eye(6)))
    if enable:
        start_qpos=data.qpos[:7].copy()
        for step in range(180):
            mj.mj_forward(m,data);target=traj[0]
            reaction=pad_servo(target-data.xpos[2:],-data.qvel[6:].reshape(-1,3),normals[0])
            reaction+=min(1,step/100)*loads[0]
            data.xfrc_applied[2:,:3]=reaction/np.maximum(1,np.linalg.norm(reaction,axis=1,keepdims=True)/(5/3))
            mj.mj_step(m,data);data.qpos[:7]=start_qpos;data.qvel[:6]=0
        data.qvel[:3]=(T[1,:3,3]-T[0,:3,3])*30
    for frame in range(len(T)):
        active=False;peak=0
        for sub in range(24):
            if enable:
                v=(traj[min(len(T)-1,frame+1)]-traj[frame])*30;target=traj[frame]+v*sub/720
                mj.mj_forward(m,data)
                cmdforce=pad_servo(target-data.xpos[2:],v-data.qvel[6:].reshape(-1,3),normals[frame]);extra=0
                if feedback:
                    # Measured pose and velocity produce forces at fingertips only, bounded by the friction cone.
                    orient=data.xmat[1].reshape(3,3);current=orient@origin+data.xpos[1]
                    error=Rotation.from_matrix(goal[frame,:3,:3]@orient.T).as_rotvec()
                    twist=np.zeros(6);mj.mj_objectVelocity(m,data,mj.mjtObj.mjOBJ_BODY,1,twist,0)
                    correction=np.r_[60*(goal_com[frame]-current)+.85*(cv[frame]-twist[3:]),(.12*error-.0035*twist[:3])/.05]
                    if control is not None:
                        kp,kr=control
                        correction=np.r_[kp*(goal_com[frame]-current)+1.2*(cv[frame]-twist[3:])+mt*acceleration[frame], (kr*error+.007*(omega[frame]-twist[:3]))/.05]
                    tryforce=loads[frame].reshape(5,3,3).sum(1)+(allocations[frame]@correction).reshape(5,3)
                    inward=np.tile(normals[frame],(5,1));inward[0]*=-1
                    norm=(tryforce*inward).sum(1,keepdims=True);ft=tryforce-norm*inward
                    norm=np.clip(norm,0.15,4.7);ft/=np.maximum(1,np.linalg.norm(ft,axis=1,keepdims=True)/(.6*norm))
                    extra=((norm*inward+ft).repeat(3,axis=0)/3)-loads[frame]
                cmdforce+=loads[frame]+extra;data.xfrc_applied[2:,:3]=cmdforce/np.maximum(1,np.linalg.norm(cmdforce,axis=1,keepdims=True)/(5/3))
            mj.mj_forward(m,data)
            if sub==0:centers.append(data.xpos[1].copy());rots.append(data.xmat[1].reshape(3,3).copy())
            for j in range(data.ncon):
                f=np.zeros(6);mj.mj_contactForce(m,data,j,f);peak=max(peak,f[0]);active|=f[0]>.01
            mj.mj_step(m,data)
        force.append(peak);touch.append(active)
    delta=np.linalg.norm(np.array(centers)-T[:,:3,3],axis=1)*1000
    ang=np.degrees(Rotation.from_matrix(np.stack(rots).transpose(0,2,1)@T[:,:3,:3]).magnitude())
    return dict(frames=[b,b+len(T)-1],max_error_mm=round(delta.max(),2),max_angle_deg=round(ang.max(),2),load_contact_frames=int(sum(touch)),peak_contact_newton=round(max(force),2),passed=bool(delta.max()<25 and ang.max()<20 and np.mean(touch)>.95 and max(force)<8))
def run(p):
    h=np.load(A/'a1-renderpeople-sample/prior.npz');z=np.load(p/'worker.npz');cfg=json.loads((p/'config.json').read_text());out={}
    for ev in cfg['slice_pinch']['events']:
        d=A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/ev['object'];out[ev['object']]={str(bias):measure(z,d,ev,h,ev['side'],bias) for bias in [0,1.5,2.5,3.5,4.5]};out[ev['object']]['no_hand']=measure(z,d,ev,h,ev['side'],0,False)
    (p/'pad_probe.json').write_text(json.dumps(dict(worker_sha256=hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest(),events=out),indent=2));print(out)
if __name__=='__main__':run(Path(sys.argv[1]))
