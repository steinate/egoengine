from fold_data import *
from contact import skin_points
from shoulder import humeral
from joints import geo
from hashlib import sha256
def score(k):
    m,h,d,G,z,ev,patch=setup(k);fit=json.loads((Path(m['layout'])/'fit.json').read_text());st=Usd.Stage.Open(fit['source']);mesh=UsdGeom.Mesh(st.GetPrimAtPath('/root/model/triangles'));faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);attrib=mesh.GetPointsAttr();normals=np.zeros_like(patch);N=len(G)
    for a,e in enumerate(ev):
        f=faces[np.any(faces==e['vertex'],axis=1)]
        for i in range(e['begin'],e['end']):
            pp=np.asarray(attrib.Get(int(d['source_frame'][i])+1))[f];nn=np.cross(pp[:,1]-pp[:,0],pp[:,2]-pp[:,0]).sum(0);normals[i,a]=nn/max(np.linalg.norm(nn),1e-12)
    skin=np.load(run/'a1-joint-replan/skin-L.npz');sets=[np.flatnonzero(np.isin(skin['dom'],[h.idx('L_'+finger+str(j)) for j in [2,3]])) for finger in ['Thumb','Index']]
    for label in sys.argv[2:]:
        dr=(folder if label=='baseline' else folder/label)/'tasks'/k
        if not (dr/'input.json').exists():continue
        cfg=json.loads((dr/'input.json').read_text());dd=np.load(cfg['worker']);g=h.fk(dd['local'],dd['world_transform']);out=[];floor=[]
        for a,e in enumerate(ev):
            b,en=e['begin'],e['end'];t=patch[b:en,a];n=normals[b:en,a];dist=[];sg=[]
            for ids in sets:
                p=skin_points(run,'L',g[b:en],ids);dlt=p-t[:,None];v=np.linalg.norm(dlt,axis=-1);dist.append(v.min(1)*1000);height=(dlt*n[:,None]).sum(2);sg.append([((v<.009)&(height*s>.0001)&(height*s<.0035)).sum(1)>=3 for s in [-1,1]])
            signed=(sg[0][0]&sg[1][1])|(sg[0][1]&sg[1][0]);dist=np.array(dist);out.append(dict(begin=b,end=en,p95=np.quantile(dist,.95,axis=1).round(2).tolist(),max=np.max(dist,axis=1).round(2).tolist(),opposed=int(signed.sum())))
        for ix in np.array_split(np.arange(N),30):
            pts=skin_points(run,'L',g[ix],slice(None));corners=np.asarray(fit['table_corners']);mask=(pts[:,:,:2]>=corners[:,:2].min(0)).all(2)&(pts[:,:,:2]<=corners[:,:2].max(0)).all(2);floor.append(float(np.where(mask,pts[:,:,2]-corners[0,2],1).min()*1000))
        r=g[:,h.idx('L_Hand'),:3,:3];world=[round(float(geo(r[t:]@r[:-t].transpose(0,2,1)).max()),2) for t in [1,15]];res=dict(events=out,table_mm=min(floor),wrist_deg=world,humeral_deg=float(abs(humeral(h,dd['local'],'L')).max()))
        (dr/'fold-contact.json').write_text(json.dumps(res));print(k,label,res,flush=True)
if __name__=='__main__':score(sys.argv[1])
