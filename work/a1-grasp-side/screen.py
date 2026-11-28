"""Screen approaches in the Worker's shoulder frame using registered object geometry."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
run=Path(sys.argv[1]);src=run/'a1-joint-replan';out=run/'a1-grasp-side'
sys.path.insert(0,str(src/'code'))
from joints import Rig,read,write
from verify import Geometry,windows
from contact import skin_points
from pxr import Usd,UsdGeom
import open3d as o3

def pose(h,g,side):
    wrist=g[:,h.idx(side+'_Hand'),:3,3]
    mcp=np.mean([g[:,h.idx(side+'_'+d+'1'),:3,3] for d in ('Index','Mid','Ring','Pinky')],0)
    return wrist,.45*wrist+.55*mcp

def normal(h,g):
    right=g[:,h.idx('R_Upperarm'),:3,3]-g[:,h.idx('L_Upperarm'),:3,3];right[:,2]=0
    return right/np.linalg.norm(right,axis=1,keepdims=True)

def audit():
 h=Rig(run);rows={}
 for f in sorted((run/'a1-recorded-camera/tasks').glob('*/input.json')):
    m=read(f);k=m['key'];data=np.load(src/'final'/k/'worker.npz');g=h.fk(data['local'],data['world_transform']);ev=windows(m);geom=Geometry(run,m);lst=[];rows[k]=lst
    for e in ev:
        s=e['side'][0].upper();b=int(e.get('begin',e.get('start',0)));end=int(e.get('end',e.get('end_exclusive',len(g))))
        if end<=b:continue
        sign=(1 if s=='R' else -1);right=normal(h,g);w,p=pose(h,g,s);pads=skin_points(run,s,g)
        name=e.get('object',e.get('link','cloth'))
        row=dict(side=s,object=name,begin=b,end=end);lst.append(row)
        try:
            if 'vertex' in e:
                fit=read(Path(m['layout'])/'fit.json');stage=Usd.Stage.Open(fit['source']);attr=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles')).GetPointsAttr()
                anchor=np.asarray(attr.Get(int(data['source_frame'][b])+1)[int(e['vertex'])]);kind='material point'
            else:
                scene,TT=geom.get(e)
                if scene is None:tri,tt=TT;tri=tri@tt[b,:3,:3].T+tt[b,:3,3]
                else:
                    mesh=scene # Reconstruct vertices with triangle/UV via the asset when available.
                    layout=Path(m['layout']).name if m.get('layout') else k
                    path=run/'a1-hoi-quality'/layout/'objects'/name/'tri.npz'
                    tri=None
                    if path.exists():
                        raw=np.load(path)['tri'];T=np.linalg.inv(TT[b]);tri=raw@T[:3,:3].T+T[:3,3]
                bands=k.startswith(('pour_redwine','pour_Baijiu','organize_the_colorful_cups','organize_the_glues','insert_the_markpen','organize_the_brushes','store_the_toothbrushes','insert_the_flower','sort_the_table_waste'))
                if tri is not None and bands:
                    xyz=tri.reshape(-1,3);z=np.median(pads[b,:,2]);v0=tri.reshape(-1,3);v1=np.roll(tri,-1,axis=1).reshape(-1,3);z=np.clip(z,np.quantile(xyz[:,2],.08),np.quantile(xyz[:,2],.92))
                    hit=(v0[:,2]<=z)!=(v1[:,2]<=z);vv=v0[hit]+(v1[hit]-v0[hit])*((z-v0[hit,2])/(v1[hit,2]-v0[hit,2]))[:,None]
                    anchor=(vv.min(0)+vv.max(0))/2;kind='body section'
                else:
                    if scene is None:
                        mesh=o3.t.geometry.RaycastingScene(nthreads=1);v=np.ascontiguousarray(tri.reshape(-1,3),'f');mesh.add_triangles(v,np.arange(len(v),dtype='uint32').reshape(-1,3));Ti=np.eye(4)
                    else:mesh=scene;Ti=TT[b]
                    pts=pads[b]@Ti[:3,:3].T+Ti[:3,3];cp=mesh.compute_closest_points(o3.core.Tensor(np.ascontiguousarray(pts,'f')),nthreads=1)['points'].numpy()
                    A=np.linalg.inv(Ti);anchor=np.median(cp@A[:3,:3].T+A[:3,3],axis=0);kind='contact surface'
            ii=np.arange(max(0,b-12),min(len(g),b+4));dx=lambda v:(sign*np.sum((v[ii]-anchor)*right[ii],1)*1000)
            row.update(anchor=anchor.tolist(),basis=right[b].tolist(),kind=kind,wrist_mm=round(float(np.median(dx(w))),2),palm_mm=round(float(np.median(dx(p))),2),entry_mm=round(float(dx(p)[min(4,len(ii)-1)]),2),at_grasp_mm=round(float(sign*(p[b]-anchor)@right[b]*1000),2))
        except Exception as ex:row['error']=str(ex)
 write(out/'screen.json',rows)
 for k,rr in rows.items():
    for v in rr:
        if 'error'in v or v['at_grasp_mm']<0 or k.startswith('pour_redwine'):print(k,v['object'],v.get('palm_mm'),v.get('at_grasp_mm'),v.get('error',''),flush=True)
if __name__=='__main__':audit()
