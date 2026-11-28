"""Measure actual below-cloth clearance and distance to its boundary at the recorded pinch."""
from review import *
result={}
for k,row in specs.items():
    if not any('vertex' in e for e in row['windows']):continue
    mesh_stage=Usd.Stage.Open(read(Path(row['input']['layout'])/'fit.json')['source'])
    cloth=UsdGeom.Mesh(mesh_stage.GetPrimAtPath('/root/model/triangles'));tri=np.asarray(cloth.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    edges=np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1);pairs,cnt=np.unique(edges,axis=0,return_counts=True);boundary=pairs[cnt==1]
    z=np.load(row['input']['worker']);h=np.median(np.array(tables[k]['corners'])[:,2]);ls=[]
    for e in row['windows']:
        a=e['begin'];b=e['end'];level=[];dist=[]
        for f in range(a,b):
            v=np.array(cloth.GetPointsAttr().Get(int(z['source_frame'][f])+1));p=v[e['vertex']];level.append((p[2]-h)*1000)
            if len(boundary):
                starts=v[boundary[:,0]];u=v[boundary[:,1]]-starts;t=np.clip(((p-starts)*u).sum(1)/np.maximum(1e-12,(u*u).sum(1)),0,1)
                dist.append(float(np.linalg.norm(starts+u*t[:,None]-p,axis=1).min())*1000)
        ls.append(dict(side=e['side'],vertex=e['vertex'],begin=a,end=b,table_height_m=float(h),material_height_start_mm=round(level[0],2),boundary_distance_start_mm=round(dist[0],2) if dist else None,frames_below_5mm=sum(v<5 for v in level),frames_below_5mm_and_15mm_inside=sum(hh<5 and dd>15 for hh,dd in zip(level,dist))))
    result[k]=ls
print(json.dumps(result,indent=2,default=int))
