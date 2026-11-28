"""Search true triangle-derived contact pairs, then rerun short and whole free-object carries."""
from cup_pinch_screen import *
from carry_hand_search import pose,clip_probe,apply_digits,DIGITS
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import qmc
from scipy.optimize import lsq_linear
import mujoco as mj
from contextlib import contextmanager

def one(side,file):
    j='LR'.index(side);s=side;raw=ART/'airborne'/PARENT/K/str(j)
    meta=json.loads((raw/'meta.json').read_text());start,stop=meta['frames']
    base=dict(np.load(ART/'media'/PARENT/K/'worker.npz'));x=np.load(file)['local'];world=base['world_transform']
    cad,_,_,_,parts=scene_inputs();T=cad['T'+str(j)];sk=rig(s);a,b=((116,352),(607,862))[j]
    fr=np.arange(len(x));pivot=np.array([.043,.033,0]);f=start
    g=fk(x,prior['parents'],world);dom=sk.bones[sk.coeff[:,:,3].argmax(1)]
    model=dict(parts,T=T[f:f+2],b=np.array(0),e=np.array(2),mass=np.array(.05))
    for name in np.load(raw/'probe.npz').files:
        if name.startswith('after_g_'):model[name]=None
    model=reskin(model,g[f:f+2],sk,s,0)
    sim,d,bones=module.simulate(model,stage='hold',inspect_geometry=lambda m,d,bs,*args:(m,d,bs))
    idx=np.array([names.index(n) for n in bones]);group=sim.geom_contype
    gid=np.array([sim.geom(n).id for n in bones]);ids=np.array([sim.body(n).id for n in bones])
    adr=sim.jnt_qposadr[sim.body_jntadr[ids]];pos=np.stack([model['after_pos_'+name][0] for name in bones]);Q0=np.stack([model['after_rot_'+name][0] for name in bones])
    inv=g[f,idx,:3,:3].transpose(0,2,1);offset=(inv@(pos-g[f,idx,:3,3])[...,None])[...,0];localQ=inv@Q0
    Q=T[f,:3,:3];X=T[f,:3,3];center=Q@pivot+X;zfloor=cad['corners'][:,2].mean()
    tipgroups={sim.geom(s+'_'+n+'3').id:n for n in DIGITS[:3]}
    sim.geom_margin[gid]=.0004
    skey=ART/'cup_contact_search'/s/file.stem;skey.mkdir(parents=True,exist_ok=True)
    rng=qmc.Sobol(14,scramble=True,seed=461+j)
    scale=np.r_[np.deg2rad([11,12,12,13,13,5,6,5]),[.005,.005,.004],np.deg2rad([13,12,12])]
    def screen(rows):
        xs=np.repeat(x[f:f+1],len(rows),axis=0)
        # Apply each sampled joint angle in a batch; all translations are inherited.
        direction=1 if s=='R' else -1
        for i,digit in enumerate(DIGITS):
            for h,weight in enumerate((.4,1.,.7),1):
                joint=names.index(s+'_'+digit+str(h));rv=np.zeros((len(rows),3));rv[:,2]=rows[:,i]*direction*weight
                if h==1:
                    if i==0:rv[:,:2]=rows[:,5:7]
                    else:rv[:,0]=rows[:,7]*direction*(i-2.5)
                xs[:,joint,:3,:3]=xs[:,joint,:3,:3]@Rot.from_rotvec(rv).as_matrix()
        G=fk(xs,prior['parents'],world if world.ndim==2 else world[f]);rot=Q@Rot.from_rotvec(rows[:,11:14]).as_matrix()@Q.T
        rot_arms=G[:,idx,:3,:3];points=(rot_arms@offset[...,None])[...,0]+G[:,idx][:,:,:3,3]
        points=(points-center)@rot.transpose(0,2,1)+center+rows[:,None,8:11]@Q.T
        mat=rot[:,None]@rot_arms@localQ
        quats=Rot.from_matrix(mat.reshape(-1,3,3)).as_quat().reshape(len(rows),len(bones),4)[:,:,[3,0,1,2]]
        res=[]
        for ii,params in enumerate(rows):
            d.qpos[adr[:,None]+np.arange(3)]=points[ii];d.qpos[adr[:,None]+np.arange(3,7)]=quats[ii]
            mj.mj_kinematics(sim,d);mj.mj_comPos(sim,d);mj.mj_collision(sim,d)
            contacts=[]
            for c in d.contact:
                gid1,gid2=c.geom
                if group[gid1]==2:gid1,gid2=gid2,gid1
                if group[gid1]!=1 or group[gid2]!=2:continue
                pt=(c.pos-X)@Q;normal=c.frame[:3]@Q
                contacts.append((int(gid2),c.dist*1000,pt,normal))
            deepest=max([max(0,-v[1]) for v in contacts],default=0)
            thumb=[t for t in contacts if tipgroups.get(t[0])=='Thumb' and t[2][0]>.031]
            others=[t for t in contacts if tipgroups.get(t[0]) in ('Index','Mid') and t[2][0]>.031]
            if not thumb or not others or deepest>4:continue
            oppose=min(t[3]@u[3] for t in thumb for u in others)
            if oppose>-.12:continue
            # Keep separated finger supports, strong opposition and small skin compression.
            pn=min(t[1] for t in thumb);qi=min(t[1] for t in others)
            cost=6*max(0,deepest-1.2)+1.5*abs(pn+.5)+1.5*abs(qi+.5)+4*(1+oppose)+.13*np.linalg.norm(params/scale)
            res.append((float(cost),params.copy(),contacts,deepest))
        return res
    top=[];draw=rng.random_base2(13)*2-1
    for block in np.array_split(np.vstack([np.zeros(14),draw*scale]),65):top+=screen(block)
    top.sort(key=lambda q:q[0]);print(s,file.stem,'geometric candidates',len(top),flush=True)
    if not top:return
    # Calculate force and moment feasibility using the physics engine's contact positions and normals.
    def wrench(q):
        _,_,contacts,_=q;by={}
        for ge,dep,pt,n in contacts:
            if dep>.22:continue
            by.setdefault(ge,[]).append((dep,pt,-n))
        rays=[]
        for ge,values in by.items():
            for dep,p,n in sorted(values,key=lambda t:t[0])[:2]:
                ort=np.cross(n,np.eye(3)[abs(n).argmin()]);ort/=max(1e-9,np.linalg.norm(ort))
                vectors=n+.45*(np.cos(np.arange(6)*np.pi/3)[:,None]*ort+np.sin(np.arange(6)*np.pi/3)[:,None]*np.cross(n,ort))
                rays.extend(np.c_[vectors,np.cross(p-np.array([0,.031,0]),vectors)/.04])
        if not rays:return 10.
        A=np.array(rays).T;target=np.r_[T[f,2,:3]*.50,[0.,0.,0.]]
        result=lsq_linear(np.r_[A,np.eye(len(rays))*.004],np.r_[target,np.zeros(len(rays))],bounds=(0,.8),method='bvls',max_iter=45)
        return np.linalg.norm(A@result.x-target)
    ranked=sorted([(q[0]+125*wrench(q),q) for q in top[:650]],key=lambda v:v[0])
    selected=[]
    for _,q in ranked:
        if all(np.linalg.norm((q[1]-p)/scale)>.78 for p in selected):selected.append(q[1])
        if len(selected)>=32:break
    window=np.clip((fr-a+24)/24,0,1);end=np.clip((b+24-fr)/25,0,1);blend=window**2*(3-2*window)*end**2*(3-2*end)
    H=T[np.clip(fr,a,b-1)]
    for i,par in enumerate(selected):
        y=x.copy();pose(y,g,H,s,par,blend,pivot);p=skey/(s+'-'+str(i)+'.npz')
        np.savez_compressed(p,local=y)
        p.with_suffix('.json').write_text(json.dumps(dict(source=str(file),source_sha=sha_file(file),material_pivot=pivot.tolist(),params=par.tolist(),begin=a,end=b,blend=[24,25])))
    print('saved',s,len(selected),flush=True)
if __name__=='__main__':one(sys.argv[1],Path(sys.argv[2]))
