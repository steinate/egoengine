from audit import *
import hashlib,sys
from scipy.spatial.transform import Rotation
root=Path.home()/'Documents/Codex/artifacts';cache=root/'a1-slender-grip'
tables=json.loads((root/'a1-camera-release/tables.json').read_text())
pri=np.load(root/'a1-renderpeople-sample/prior.npz')
for k in sys.argv[1:]:
 p=cache/'final'/k;cfg=json.loads((p/'config.json').read_text())
 z=np.load(p/'worker.npz');old=np.load(root/'a1-camera-release/release/final'/k/'worker.npz')
 assert all(np.array_equal(z[j],old[j]) for j in ('time','source_frame','world_transform','ego'))
 corners=np.array(tables[k]['corners']);center=corners.mean(0);edges=np.roll(corners,-1,axis=0)-corners;u=edges[0]/np.linalg.norm(edges[0]);v=edges[1]/np.linalg.norm(edges[1]);axes=np.stack([u,v],1);half=np.ptp((corners-center)@axes,axis=0)*.5
 report={}
 for side in set(ev['source']['side'] for ev in cfg['events']):
  skin=Skin(cache/f'a1-slender-grip/skin-{side}.npz',pri,side)
  rows=[]
  for d in (old,z):
    depths=[];g=fk(d['local'],pri['parents'],d['world_transform'])
    wrist=skin.names.index(side+'_Hand');mat=d['local'][:,wrist,:3,:3]
    speed=np.rad2deg(Rotation.from_matrix(mat[:-1].transpose(0,2,1)@mat[1:]).magnitude()).max()
    for gg in g:
        vv=skin.points(gg)*.001;outside=abs((vv-center)@axes)-half
        separation=np.maximum(outside.max(1),vv[:,2]-center[2])
        depths.append(float(-separation.min()*1000))
    rows.append((np.array(depths),speed))
  a,b=rows
  report[side]=dict(table_peak_before_after_mm=[round(max(0,float(y[0].max())),2) for y in rows],
       wrist_peak_before_after_deg=[round(float(y[1]),2) for y in rows],table_worse_frames=int(((b[0]>2)&(b[0]>a[0]+2)).sum()))
 print(k,report,flush=True)
 cfg['table_and_wrist_check']=report;(p/'config.json').write_text(json.dumps(cfg,indent=2))
