from pathlib import Path
import sys,json,numpy as np
from scipy.spatial import ConvexHull
root=Path(__file__).resolve().parent;run=root.parent;sys.path.insert(0,str(run/'a1-slender-grip'));from audit import fk,Skin
h=np.load(run/'human41/output/worker-mocap-prior.npz');tables=json.loads((run/'a1-camera-release/tables.json').read_text())
for r in json.loads((root/'batch.json').read_text()):
 k=r['key'];init=json.loads((root/'result'/(k+'.json')).read_text());tr=tables[k].get('corners');out={}
 if tr and any(v['ranges'] for v in init['table'].values()):
    eq=ConvexHull(np.array(tr)[:,:2]).equations;top=np.median(np.array(tr)[:,2]);c=r['config'];z=np.load(c['views'][r['recorded_view']]['input']['worker']);g=fk(z['local'],h['parents'],z['world_transform'])
    for s,initial in init['table'].items():
        if not initial['ranges']:continue
        p=run/'a1-slender-grip'/('skin-'+s+'.npz');sk=Skin(p,h,s);tri=np.load(p)['tri'];eds=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
        flag=np.zeros(len(g),bool)
        for a,b in initial['ranges']:
            for f in range(a,b+1):
                v=sk.points(g[f])*.001;zv=v[:,2]-top;ds=zv[eds];cross=eds[(ds.min(1)<-.0025)&(ds.max(1)>.0025)]
                if len(cross)<3:continue
                p1,p2=v[cross[:,0]],v[cross[:,1]];t=(top-p1[:,2])/(p2[:,2]-p1[:,2])
                xy=(p1+t[:,None]*(p2-p1))[:,:2];flag[f]=np.count_nonzero((xy@eq[:,:2].T+eq[:,2]).max(1)<-.008)>=3
        ix=np.flatnonzero(np.diff(np.r_[False,flag,False]));out[s]=[[int(a),int(b-1)] for a,b in zip(ix[::2],ix[1::2]) if b-a>=4]
 (root/'table').mkdir(exist_ok=True);(root/'table'/(k+'.json')).write_text(json.dumps(out))
