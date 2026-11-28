"""Roll out the actual linked Worker hand, including inter-digit collisions and torque-limited ball joints."""
from carry_hand_search import rig,source,fk,names,prior,ART,twist,np,R,DIGITS
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Slerp
import mujoco as mj
import xml.etree.ElementTree as ET
import json,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
E=ET.SubElement
def vec(x):return ' '.join(f'{u:.9g}' for u in np.ravel(x))
def quat(rot):return R.from_matrix(rot).as_quat()[...,[3,0,1,2]]
def nearest_cloud(v):
    if len(v)<4:return None
    return v[ConvexHull(v).vertices]
def cap(v,m):return v*np.minimum(1,m/np.maximum(1.e-8,np.linalg.norm(v,axis=-1,keepdims=True)))
class LinkedRig:
    def __init__(self,p):
        self.meta=json.loads(p.with_name('meta.json').read_text());meta=self.meta;self.probe=p;z=dict(np.load(p));raw=source(meta['key'],meta['variant'],meta['worker']);motion=dict(np.load(raw));self.motion=motion;a,b=meta['frames'];self.a=a;self.b=b;self.x=motion['local'][a:b];self.world=motion['world_transform'];self.gs=fk(self.x,prior['parents'],self.world if self.world.ndim==2 else self.world[a:b]);self.T=z['T'];self.mid=len(self.T)//2
        asset=ART/'asset_mass'/(meta['key']+'.json');d=json.loads(asset.read_text())['values'].get(meta['object']) if asset.is_file() else None;self.source_mass=bool(d and len(d['bodies'])==1);self.mass=d['bodies'][0]['mass_kg'] if self.source_mass else .05;self.sides=meta['sides']
        xml=ET.Element('mujoco');E(xml,'compiler',angle='radian',inertiafromgeom='false');opt=E(xml,'option',timestep=str(1/360),integrator='implicitfast',cone='elliptic',iterations='45');E(opt,'flag',multiccd='enable');defs=E(xml,'default');E(defs,'geom',friction='.65 .002 .0001',condim='3',solref='.004 1',solimp='.92 .995 .001')
        lib=E(xml,'asset');world=E(xml,'worldbody');contact=E(xml,'contact');T=self.T[0];obj=E(world,'body',name='object',pos=vec(T[:3,3]),quat=vec(quat(T[:3,:3])));E(obj,'freejoint',name='free_object')
        def geom(body,name,xyz,typ,aff):
            v=nearest_cloud(xyz)
            if v is None:return
            E(lib,'mesh',name=name,vertex=vec(v));E(body,'geom',name=name,type='mesh',mesh=name,contype=str(typ),conaffinity=str(aff))
        verts=[z[i] for i in z if i.startswith('obj_')];hulls=[ConvexHull(p) for p in verts];weights=[];centers=[]
        for j,(points,h) in enumerate(zip(verts,hulls)):
            v=points[h.simplices];ref=points.mean(0);w=np.abs(np.einsum('ij,ij->i',v[:,0]-ref,np.cross(v[:,1]-ref,v[:,2]-ref)))/6;weights.extend(w);centers.extend((v.sum(1)+ref)/4);geom(obj,'object_'+str(j),points,1,2)
        size=np.ptp(np.concatenate(verts),axis=0);E(obj,'inertial',pos=vec(np.average(centers,axis=0,weights=weights)),mass=str(self.mass),diaginertia=vec(np.maximum(1e-7,self.mass*(sum(size**2)-size**2)/12)))
        self.palms={};self.links={};self.lookup={};refid=self.mid;g=self.gs[refid]
        for s in self.sides:
            sk=rig(s);cloud=sk.points(g)*.001;dom=sk.bones[sk.coeff[:,:,3].argmax(1)];wr=names.index(s+'_Hand');palm=E(world,'body',name=s+'_palm',mocap='true',pos=vec(self.gs[0,wr,:3,3]),quat=vec(quat(self.gs[0,wr,:3,:3])));self.palms[s]=wr
            geom(palm,s+'_palmgeom',(cloud[dom==wr]-g[wr,:3,3])@g[wr,:3,:3],2,1);jointlist=[]
            for digit in DIGITS:
                parent=palm;prev=[]
                for h in (1,2,3):
                    tag=s+'_'+digit+str(h);bone=names.index(tag);ref=prior['rest'][bone];body=E(parent,'body',name=tag,pos=vec(self.x[refid,bone,:3,3]),quat=vec(quat(ref[:3,:3])))
                    E(body,'joint',type='ball',name=tag,limited='true',range=vec([0,np.deg2rad(115 if digit=='Thumb' else 125)]),damping='.008',armature='.00008')
                    v=(cloud[dom==bone]-g[bone,:3,3])@g[bone,:3,:3];geom(body,'geom_'+tag,v,2,3)
                    E(body,'inertial',mass=str([.014,.009,.006][h-1]),pos=vec(v.mean(0)),diaginertia='0.000012 0.000012 0.00001');parent=body
                    if h<=2:E(contact,'exclude',body1=s+'_palm',body2=tag)
                    for prv in prev:E(contact,'exclude',body1=prv,body2=tag)
                    prev.append(tag);jointlist.append((tag,bone,h));self.lookup[tag]=bone
            self.links[s]=jointlist
        self.xml=ET.tostring(xml,encoding='unicode');self.model=mj.MjModel.from_xml_string(self.xml);self.tags=list(self.lookup);self.bones=[self.lookup[v] for v in self.tags];m=self.model;self.qidx=np.stack([m.jnt_qposadr[m.joint(v).id]+np.arange(4) for v in self.tags]);self.didx=np.stack([m.jnt_dofadr[m.joint(v).id]+np.arange(3) for v in self.tags]);self.hids={s:m.body_mocapid[m.body(s+'_palm').id] for s in self.sides};self.native=self.x[:,self.bones,:3,:3];self.rest=prior['rest'][self.bones,:3,:3]
        self.sub=12;self.grid=np.arange((len(self.x)-1)*self.sub+1)/self.sub;frames=np.arange(len(self.x))
        self.roots={s:(np.stack([np.interp(self.grid,frames,self.gs[:,w,i,3]) for i in range(3)],axis=1),Slerp(frames,R.from_matrix(self.gs[:,w,:3,:3]))(self.grid).as_quat()[:,[3,0,1,2]]) for s,w in self.palms.items()}
    def rollout(self,curls,mu=.65,stiff=.75,loaded=True,save=False):
        m=self.model;m.geom_friction[:,0]=mu;d=mj.MjData(m);T=self.T;d.qvel[:6]=twist(T);R0=self.rest.transpose(0,2,1)@self.native;times=np.arange(len(T));rv=np.zeros((len(self.bones),3))
        for j,name in enumerate(self.tags):
            side=name[0];sgn=1 if side=='R' else -1;digit=next(i for i,t in enumerate(DIGITS) if t in name);h=int(name[-1]);rv[j,2]=sgn*curls[digit]*[.48,1.,.68][h-1]
            if h==1 and digit==0:rv[j,0]=curls[5];rv[j,1]=curls[6]
        offset=R.from_rotvec(rv).as_matrix();aim=np.stack([Slerp(times,R.from_matrix(R0[:,j]))(self.grid).as_quat() for j in range(len(self.bones))],axis=1);target=R.from_quat(aim.reshape(-1,4)).as_matrix().reshape(len(aim),len(self.bones),3,3)@offset
        d.qpos[self.qidx]=quat(R0[0]);d.qvel[self.didx]=R.from_matrix(R0[0].transpose(0,2,1)@R0[1]).as_rotvec()*30;mj.mj_forward(m,d)
        dispatch=m.geom_contype;hand_geom=dispatch==2;orig=m.geom_contype.copy();aff=m.geom_conaffinity.copy()
        if not loaded:m.geom_contype[hand_geom]=0;m.geom_conaffinity[hand_geom]=0
        samples=[];hist=[];hits=[];normal=0.;priorhit=False;peak_tau=np.array([.37 if tag.endswith('1') else .22 for tag in self.tags])[:,None];tmax=0;hand_error=[];last=len(self.grid)-1
        try:
            for i,frame in enumerate(self.grid):
                for s,(pos,ori) in self.roots.items():
                    hid=self.hids[s];d.mocap_pos[hid]=pos[i];d.mocap_quat[hid]=ori[i]
                mat=R.from_quat(d.qpos[self.qidx][:,[1,2,3,0]]).as_matrix();err=R.from_matrix(mat.transpose(0,2,1)@target[i]).as_rotvec();torque=cap(stiff*err-.014*d.qvel[self.didx],peak_tau);tmax=max(tmax,np.linalg.norm(torque,axis=1).max());d.qfrc_applied[self.didx]=torque
                mj.mj_forward(m,d)
                for ix in range(d.ncon):
                    c=d.contact[ix];g1,g2=c.geom1,c.geom2
                    if {m.geom_contype[g1],m.geom_contype[g2]}=={1,2}:
                        F=np.zeros(6);mj.mj_contactForce(m,d,ix,F);normal=max(normal,float(F[0]));priorhit|=F[0]>.01
                if i%self.sub==0:
                    hist.append((d.xpos[m.body('object').id].copy(),d.xquat[m.body('object').id].copy()));hits.append(priorhit);priorhit=False
                    if save:samples.append(self.rest@mat)
                    hand_error.append(np.rad2deg(np.linalg.norm(err,axis=1).max()))
                if i<last:mj.mj_step(m,d)
        finally:m.geom_contype[:]=orig;m.geom_conaffinity[:]=aff
        pos=np.stack([v for v,q in hist]);qr=R.from_quat(np.stack([q[[1,2,3,0]] for v,q in hist]));dst=np.linalg.norm(pos-T[:,:3,3],axis=1)*1000;angles=(qr.inv()*R.from_matrix(T[:,:3,:3])).magnitude()*180/np.pi
        r=dict(passed=bool(dst.max()<25 and angles.max()<20 and np.mean(hits)>.95),max_carry_error_mm=round(float(dst.max()),2),max_carry_rotation_deg=round(float(angles.max()),2),contact_fraction=round(float(np.mean(hits)),3),end_error_mm=round(float(dst[-1]),2),max_joint_tracking_deg=round(float(max(hand_error)),2),peak_torque_Nm=round(float(tmax),3),peak_normal_per_contact_N=round(normal,2));return r,np.array(samples) if save else None
def work(p):
    try:
        rig0=LinkedRig(p);meta=rig0.meta;dest=ART/'linked_hand'/meta['variant']/meta['key']/str(meta['event']);dest.mkdir(exist_ok=True,parents=True);out=dest/'result.json';solver=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if out.exists() and json.loads(out.read_text()).get('solver')==solver:return
        shape=np.array([.62,1.,.94,.84,.78,0,0]);cases=[(x*shape,.75) for x in [0,.07,-.07,.16,-.16]];trials=[];best=None
        for curl,stiff in cases:
            test,local=rig0.rollout(curl,stiff=stiff,save=True);loss=test['max_carry_error_mm']+.5*test['max_carry_rotation_deg']+20*(1-test['contact_fraction']);trials.append(dict(command_rad=curl.tolist(),joint_kp=stiff,trial=test))
            if best is None or loss<best[0]:best=(loss,curl,local,test)
        _,curl,rot,test=best;weak,_=rig0.rollout(curl,mu=.45);null,_=rig0.rollout(np.zeros(7),loaded=False);np.savez_compressed(dest/'actual_joints.npz',local_R=rot,bone_ids=rig0.bones,frame=np.arange(rig0.a,rig0.b))
        record=dict(**meta,solver=solver,operator='original Worker serial phalanges; palm driven by original wrist; 3DoF bounded torque per digit joint; gravity and native object convex decomposition, interdigit collision; no object drive or force',mass_kg=rig0.mass,authored_mass=rig0.source_mass,trials=trials,selected=test,command_rad=curl.tolist(),low_friction=weak,no_hand=null)
        out.write_text(json.dumps(record));print(meta['key'],meta['event'],test,flush=True)
    except Exception:
        import traceback
        print(str(p),traceback.format_exc(),flush=True)
if __name__=='__main__':
    todo={}
    for p in sorted(ART.glob('airborne/*/*/*/probe.npz'),key=lambda f:f.stat().st_mtime,reverse=True):
        meta=json.loads(p.with_name('meta.json').read_text());key=meta['key'],meta['event'];todo.setdefault(key,p)
    with ProcessPoolExecutor(4) as ex:list(ex.map(work,todo.values()))
