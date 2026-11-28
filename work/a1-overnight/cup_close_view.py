"""Record a supplementary oblique detail camera for each cup. The official view files stay independent."""
from cup_table_fit import *
import subprocess
def build(v):
    k=K;out=HERE/'cup_close_view'/v/k;source=HERE/'media'/v/k/'front'
    dirs=[]
    for j,e in enumerate(specs[k]['windows']):
        a,b=e['begin'],e['end'];s=e['side'];tri,T=extract(k,j)
        m=patch(k,j);xyz=(T[a:b,:3,:3]@m['points'].mean(0)[:,None])[...,0]+T[a:b,:3,3]
        target=(xyz.min(0)+xyz.max(0))*.5
        # Each camera is fixed in world space through all 1007 frames.
        direction=unit(np.array([.8,-.48 if s=='L' else .48,.73]));camera=target+direction*.67
        right=unit(np.cross([0.,0.,1.],direction));vertical=np.cross(direction,right);M=np.eye(4);M[:3,:3]=np.stack([right,vertical,direction],axis=1);M[:3,3]=camera
        z=dict(np.load(source/'extrinsics.npz'));n=len(z['frame_index']);cv=M@np.diag([1,-1,-1,1]);z.update(T_world_from_camera_usd=np.tile(M,(n,1,1)),T_world_from_camera_cv=np.tile(cv,(n,1,1)),T_camera_cv_from_world=np.tile(np.linalg.inv(cv),(n,1,1)))
        px=(xyz-camera)@M[:3,:3];angles=np.abs(px[:,:2]/px[:,2:]);focal=float(min(800,230/max(angles[:,0]),119/max(angles[:,1])))
        z['K_fx_fy_cx_cy']=np.tile([focal,focal,320.,180.],(n,1));d=out/s;d.mkdir(parents=True,exist_ok=True);np.savez_compressed(d/'extrinsics.npz',**z);meta=read(source/'input.json');meta.update(camera_source='Supplementary fixed cup inspection view '+s,full_body=True,view='inspection');(d/'input.json').write_text(json.dumps(meta));dirs.append(str(d))
    with (out/'render.log').open('a') as fp:subprocess.run(['bash',str(run/'run_env41.sh'),str(run/'a1-camera-release/render.py'),*dirs],stdout=fp,stderr=subprocess.STDOUT,check=True)
    for d in map(Path,dirs):
        r=read(d/'render.json');assert r['frames']==plan[k]['frames'] and r['max_pts_error_s']<.001 and sha(d/'pair.mp4')==r['output_sha256']
    print('complete',v,flush=True)
