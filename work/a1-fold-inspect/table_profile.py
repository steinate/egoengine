from fold_data import *
from contact import skin_points
k=sys.argv[1]; inp=folder/'tasks'/k;m=json.loads((inp/'input.json').read_text());fit=json.loads((Path(m['layout'])/'fit.json').read_text());cor=np.array(fit['table_corners']);h=Rig(run)
for label in sys.argv[2:]:
    dr=(folder if label=='baseline' else folder/label)/'tasks'/k
    if not (dr/'input.json').exists():continue
    cfg=json.loads((dr/'input.json').read_text());data=np.load(cfg['worker']);g=h.fk(data['local'],data['world_transform']);vals=[]
    for ix in np.array_split(np.arange(len(g)),50):
        p=skin_points(run,'L',g[ix],slice(None));inside=(p[:,:,:2]>=cor[:,:2].min(0)).all(2)&(p[:,:,:2]<=cor[:,:2].max(0)).all(2)
        vals.extend(np.where(inside,p[:,:,2]-cor[0,2],1).min(1)*1000)
    v=np.asarray(vals);np.save(dr/'table_mm.npy',v);bad=np.where(v<-2)[0];print(label,[(u[0],u[-1],round(v[u].min(),1)) for u in np.split(bad,np.where(np.diff(bad)>1)[0]+1) if len(u)])
