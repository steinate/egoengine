"""Check the two original blocks as separate passive rigid bodies in the same tray carry."""
from airborne_inertia import module, twist, np, ART
from pathlib import Path
import json, hashlib
from scipy.spatial.transform import Rotation
from xml.etree.ElementTree import SubElement
import mujoco
class Payload:
    def __init__(self, pieces):
        self.pieces=pieces
        self.records=[]
    def add_bodies(self,world,mesh):
        for key,(T,parts,mass) in self.pieces.items():
            j=SubElement(world,'body',name=key,pos=module.vec(T[0,:3,3]),quat=module.vec(module.quat(T[0,:3,:3])))
            SubElement(j,'freejoint')
            xyz=np.concatenate(parts); corners=np.array([xyz.min(0),xyz.max(0)]);span=np.ptp(corners,axis=0)
            SubElement(j,'inertial',mass=str(mass),pos=module.vec(corners.mean(0)),diaginertia=module.vec(np.maximum(1e-7,mass*(sum(span**2)-span**2)/12)))
            # Separate dynamic solids collide with each other, with the tray and with either hand.
            for i,pts in enumerate(parts):mesh(j,key+str(i),pts,8,11)
    def initialize_velocity(self,m,d):
        for key,(T,_,_) in self.pieces.items():
            addr=m.jnt_dofadr[m.body_jntadr[m.body(key).id]]; d.qvel[addr:addr+6]=twist(T)
    def sample(self,m,d,frame):
        tray=m.body('object').id
        row={}
        for key,(T,_,_) in self.pieces.items():
            i=m.body(key).id
            row[key]={'position_error_mm':float(1000*np.linalg.norm(d.xpos[i]-T[frame,:3,3])),'rotation_error_deg':float(np.rad2deg(Rotation.from_matrix(d.xmat[i].reshape(3,3).T@T[frame,:3,:3]).magnitude())), 'supports':[]}
            for c in range(d.ncon):
                con=d.contact[c]; ids=[m.geom_bodyid[a] for a in [con.geom1,con.geom2]]
                if i not in ids:continue
                f=np.zeros(6);mujoco.mj_contactForce(m,d,c,f);other=ids[1-ids.index(i)]
                if f[0]>.01:row[key]['supports'].append(m.body(other).name)
        self.records.append(row)
    def summary(self):
        return {k:dict(max_position_error_mm=max(r[k]['position_error_mm'] for r in self.records),max_rotation_error_deg=max(r[k]['rotation_error_deg'] for r in self.records),last_supports=sorted(set(self.records[-1][k]['supports'])),support_fraction=sum(bool(set(r[k]['supports']) & ({'object'}|set(self.pieces)-{k})) for r in self.records)/len(self.records)) for k in self.pieces}
def run(version="overnight_loaded_tray"):
    k='stack_the_boxes_left_right';d=ART/'airborne'/version/k;pose=np.load(d/'1/cargo.npz');mass=json.loads((ART/'asset_mass'/(k+'.json')).read_text())['values']
    cargo={}
    for idx in (0,2):
        p=d/str(idx);m=json.loads((p/'meta.json').read_text());z=np.load(p/'probe.npz');cargo['block'+str(idx)]=(pose['T'+str(idx)],[z[s] for s in z.files if s.startswith('obj_')],mass[m['object']]['bodies'][0]['mass_kg'])
    probe=d/'1/probe.npz';z=dict(np.load(probe));z['initial_object_twist']=twist(z['T']);z['mass']=np.array(mass['place_object']['bodies'][0]['mass_kg'])
    result={}
    for name,mu,hand in [('nominal',.65,True),('reduced_friction',.45,True),('free_fall',.65,False)]:
        payload=Payload(cargo);model=z if hand else {k:(v+[3.,0,0] if k.startswith('after_pos_') else v) for k,v in z.items()}
        tray=module.simulate(model,mu=mu,stage='hold',payload=payload);s=payload.summary()
        result[name]=dict(tray=tray,blocks=s,passed=bool(tray['passed'] and tray['peak_normal_per_contact_N']<100 and all(a['max_position_error_mm']<25 and a['max_rotation_error_deg']<20 and a['support_fraction']>.95 and a['last_supports'] for a in s.values())))
        print(name,result[name],flush=True)
    rec=dict(worker=json.loads((d/'1/meta.json').read_text())['worker'],hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (probe,d/'1/cargo.npz',Path(__file__),Path(module.__file__))},trials=result)
    (d/'1/loaded-trial.json').write_text(json.dumps(rec))
if __name__=='__main__':
    import sys
    run(*sys.argv[1:])
