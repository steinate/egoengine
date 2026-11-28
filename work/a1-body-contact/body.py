"""Worker torso shape from horizontal sections of the native fitted jacket, measured in the chest frame."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy import sparse
from scipy.spatial import ConvexHull
run=Path.cwd()
root=run/'a1-body-contact'; reg=run/'a1-slim/published'
sys.path[:0]=[str(run/'a1-joint-replan/code'),str(run/'a1-sort-posture')]
from joints import Rig,read,write,measure,geo
from fit import arm,params,mats,lo,hi
from shoulder import humeral
from joint_axes import evaluate
h=Rig(run)
angles=np.arange(20)*2*np.pi/20
normals=np.stack([np.cos(angles),np.sin(angles)],1)

def cloud(M,G):return M@G[:,:3,:].transpose(0,2,1).reshape(-1,3)
def create():
    from surface import make_model
    k='sort_the_rubbish_1l1r';d=dict(np.load(reg/k/'worker.npz'))
    G=h.fk(h.rest[None],np.eye(4))[0]
    def get(garments):
        return make_model(k,d,garments=garments,mesh_mode='source')
    L,faces,materials,_,_,_,_,side,kind,dom=get(True)
    p=cloud(L,G);origin=G[h.idx('Spine02'),:3,3]
    # Use actual jacket panels weighted to the torso. Exclude the mobile sleeves and the neck opening.
    body=np.isin(dom,['Spine02','Spine01','Waist','Pelvis','Hip','NeckTwist01','L_Clavicle','R_Clavicle'])
    f=faces[(materials==1)&body[faces].all(1)]
    P=p[f]-origin
    chest=G[h.idx('Spine02'),:3,:3]
    levels=np.arange(-.28,.216,.012)
    sections=[]
    for z in levels:
        selected=P[(P[:,:,2].min(1)<=z)&(P[:,:,2].max(1)>=z)]
        parts=[]
        for a,b in ((0,1),(1,2),(2,0)):
            u,v=selected[:,a],selected[:,b];inside=(u[:,2]-z)*(v[:,2]-z)<=0
            u,v=u[inside],v[inside]
            parts.extend((u+(v-u)*((z-u[:,2])/(v[:,2]-u[:,2]+1e-15))[:,None])[:,:2])
        sections.append(np.max(np.array(parts)@normals.T,axis=0) if len(parts)>3 else np.full(len(normals),np.nan))
    valid=np.all(np.isfinite(sections),axis=1)
    np.savez(root/'shape.npz',z=levels[valid],support=np.array(sections)[valid],chest=chest)
    L,faces,_,_,_,_,_,side,kind,dom=get(False)
    for ix,s in enumerate('LR'):
        for part,mask in [('hand',kind==0),('forearm',kind==1)]:
            sparse.save_npz(root/(s+part+'.npz'),L[(side==ix)&mask])
    print('levels',levels[valid][[0,-1]],'sample support',np.array(sections)[valid][12].round(2),flush=True)

def shape():
    z=np.load(root/'shape.npz');return z['z'],z['support'],z['chest']
def chest_coords(points,G,chest):
    cell=G[h.idx('Spine02')]
    return (points-cell[:3,3])@cell[:3,:3]@chest.T
def clearance(p,data):
    levels,support,_=data
    f=np.clip((p[:,2]-levels[0])/(levels[1]-levels[0]),0,len(levels)-1.000001)
    j=f.astype(int);a=f-j
    boundary=support[j]*(1-a[:,None])+support[j+1]*a[:,None]
    return np.maximum.reduce(((p[:,:2]@normals.T-boundary).max(1),levels[0]-p[:,2],p[:,2]-levels[-1]))
def meshes():
    return {s+part:sparse.load_npz(root/(s+part+'.npz')) for s in 'LR' for part in ('hand','forearm')}
def inspect(k,file=None,output='before'):
    d=dict(np.load(file or reg/k/'worker.npz'));g=h.fk(d['local'],d['world_transform']);data=shape();models=meshes();report={}
    for name,M in models.items():
        # First reject distant hands with a conservative bounding sphere. Evaluate full native skin near the trunk.
        dist=[]
        for G in g:
            p=chest_coords(cloud(M,G),G,data[2])
            c=clearance(p,data)
            dist.append(c.min())
        dist=np.array(dist);report[name]=dict(peak_mm=round(float(max(0,-dist.min())*1000),2),worst=int(dist.argmin()),severe_frames=int((dist<-.022).sum()),over_10mm=int((dist<-.01).sum()))
    write(root/output/(k+'.json'),report)
    print(k,[(n,t['peak_mm']) for n,t in report.items() if t['peak_mm']>22],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='create':create()
    else:
        for k in sys.argv[1:]:inspect(k)
