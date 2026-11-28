"""Independent audit of the rendered hand vertices and non-neighbouring finger triangles."""
from pathlib import Path
import argparse,json
import numpy as np
from solve import HOLD,TABLE,read_field

def edge_hits(a,b):
    e1=b[:,1]-b[:,0];e2=b[:,2]-b[:,0]
    edge=np.roll(a,-1,axis=1)-a
    p=np.cross(edge,e2[:,None]);det=(p*e1[:,None]).sum(2)
    valid=abs(det)>1e-11; inv=1/np.where(valid,det,1.)
    rel=a-b[:,:1];u=inv*(rel*p).sum(2)
    q=np.cross(rel,e1[:,None]);v=inv*(edge*q).sum(2);t=inv*(q*e2[:,None]).sum(2)
    return bool(np.any(valid&(u>=0)&(v>=0)&(u+v<=1)&(t>=0)&(t<=1)))

def intersects(a,b):
    pairs=np.where(np.all((a.min(1)[:,None]<=b.max(1))&(a.max(1)[:,None]>=b.min(1)),axis=2))
    A,B=a[pairs[0]],b[pairs[1]]
    return edge_hits(A,B) or edge_hits(B,A)

def check(rig,old,new,field,holder):
    r=np.load(rig);weights=r['weights'];names=r['names'][r['arms']].tolist()
    right=np.array([n.endswith('_r') and (n=='hand_r' or n.startswith(('thumb','index','middle','ring','pinky'))) for n in names])
    sel=np.flatnonzero(weights[:,right].sum(1)>.7);W=weights[sel];V=np.c_[r['vertices'][sel],np.ones(len(sel))]
    tri=r['tri'];faces=[]
    for digit in ('index','middle'):
        cols=[i for i,n in enumerate(names) if n.startswith(digit+'_') and n.endswith('_r')]
        pick=(weights[:,cols].sum(1)>.5)
        faces.append(np.searchsorted(sel,tri[np.all(pick[tri]&np.isin(tri,sel),axis=1)]))
    T,barrel=read_field(field);H,rim=read_field(holder)
    report={}
    for tag,p in [('before',old),('after',new)]:
        M=np.load(p)['matrices'];rows=[]
        for f,pose in enumerate(M):
            pts=np.einsum('vij,vj->vi',(W@pose[:,:3].reshape(-1,12)).reshape(-1,3,4),V)
            pen=barrel((pts-T[f,:3,3])@T[f,:3,:3]*1000)
            holder_gap=rim((pts-H[f,:3,3])@H[f,:3,:3]*1000)
            rows.append([intersects(pts[faces[0]],pts[faces[1]]),pen.min(),holder_gap.min(),(pts[:,2].min()-TABLE)*1000])
        a=np.array(rows);results={}
        for name,chunk in [('hold',a[slice(*HOLD)]),('approach',a[:HOLD[0]]),('release',a[HOLD[1]:])]:
            results[name]=dict(frames=len(chunk),finger_intersection_frames=int(chunk[:,0].sum()),
                deepest_pen_mm=round(float(max(0,-chunk[:,1].min())),2),deepest_holder_mm=round(float(max(0,-chunk[:,2].min())),2),
                deepest_table_mm=round(float(max(0,-chunk[:,3].min())),2))
        report[tag]=results
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('rig','old','new','field','holder'):p.add_argument(key,type=Path)
    print(json.dumps(check(**vars(p.parse_args())),indent=2))
