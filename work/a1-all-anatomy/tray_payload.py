"""Replay two passive blocks on the freely moving rim-held tray, from rest."""
import numpy as np, mujoco
from scipy.spatial.transform import Rotation
from xml.etree.ElementTree import SubElement
try:
 import dynamic_passive as module
except ImportError:
 from free_load import physics as module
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
            addr=m.jnt_dofadr[m.body_jntadr[m.body(key).id]]; d.qvel[addr:addr+6]=0
    def sample(self,m,d,frame):
        tray=m.body('object').id
        row={}
        for key,(T,_,_) in self.pieces.items():
            i=m.body(key).id
            row[key]={'position_error_mm':float(1000*np.linalg.norm(d.xpos[i]-T[frame,:3,3])),'rotation_error_deg':float(np.rad2deg(Rotation.from_matrix(d.xmat[i].reshape(3,3).T@T[frame,:3,:3]).magnitude())), 'supports':[], 'z':float(d.xpos[i,2])}
            for c in range(d.ncon):
                con=d.contact[c]; ids=[m.geom_bodyid[a] for a in [con.geom1,con.geom2]]
                if i not in ids:continue
                f=np.zeros(6);mujoco.mj_contactForce(m,d,c,f);other=ids[1-ids.index(i)]
                if f[0]>.01:row[key]['supports'].append(m.body(other).name)
        self.records.append(row)
    def summary(self):
        return {k:dict(rise_mm=1000*(max(r[k]['z'] for r in self.records)-self.records[0][k]['z']),max_position_error_mm=max(r[k]['position_error_mm'] for r in self.records),max_rotation_error_deg=max(r[k]['rotation_error_deg'] for r in self.records),last_supports=sorted(set(self.records[-1][k]['supports'])),support_fraction=sum(bool(set(r[k]['supports']) & ({'object'}|set(self.pieces)-{k})) for r in self.records)/len(self.records)) for k in self.pieces}
