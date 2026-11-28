"""Supplement external dataset views with the native Worker's binocular midpoint and a fixed work direction."""
from solve import *
import tarfile,subprocess
from prepare import remote
def gaze(row):
    k=row['key'];p=dest/k;v=row['recorded_view'];src=read(p/v/'source.json');code=src['convention']
    if not (src.get('full_body') or 'top camera' in code or 'Garment' in code):return None
    z=np.load(p/'worker.npz');G=fk(z['local'],parents,z['world_transform']);eyes=G[:,[names.index('L_Eye'),names.index('R_Eye')]][:,:,:3,3].mean(1)
    # Fix horizontal heading to the body and the viewing angle to the work area for the entire clip.
    across=np.median(G[:,jids('R')[0],:3,3]-G[:,jids('L')[0],:3,3],axis=0);across[2]=0;across=unit(across);forward=np.cross([0,0,1],across);targets=[]
    for e in row['events']:
        a,b=e.get('start',e.get('begin')),e.get('end_exclusive',e.get('end'));s=e['side'][0].upper()
        targets.extend(G[a:b:6,jids(s)[2],:3,3])
    focus=np.median(targets,axis=0);anchor=np.median(eyes,axis=0)
    if np.dot(forward,focus-anchor)<0:forward=-forward
    pitch=np.clip(np.arctan2(anchor[2]-focus[2],np.linalg.norm((focus-anchor)[:2])),np.deg2rad(27),np.deg2rad(69))
    ray=forward*np.cos(pitch)-np.array([0.,0.,1.])*np.sin(pitch);right=unit(np.cross(ray,[0.,0.,1.]));up=np.cross(right,ray)
    n=len(eyes);T=np.tile(np.eye(4),(n,1,1));T[:,:3,:3]=np.stack([right,up,-ray],1);T[:,:3,3]=eyes;cv=T@np.diag([1,-1,-1,1]);dr=p/'eyes';dr.mkdir(exist_ok=True)
    zz=dict(np.load(p/v/'extrinsics.npz'));zz.update(T_world_from_camera_usd=T,T_world_from_camera_cv=cv,T_camera_cv_from_world=np.linalg.inv(cv),K_fx_fy_cx_cy=np.tile([318.,318.,319.5,179.5],(n,1)))
    np.savez_compressed(dr/'extrinsics.npz',**zz);c=read(p/'analysis.json');base='posture' if c.get('torso_shoulder_fit') else ('release' if (p/'anatomy-first').exists() else 'final')
    src.update(worker=remote+'/'+base+'/'+k+'/worker.npz',worker_sha256=c['worker_sha256'],full_body=False,convention='native Worker binocular midpoint; fixed body heading and task pitch')
    for prop in ('worker_guard','front_surface','ego_mesh','sleeve_start'):src.pop(prop,None)
    (dr/'input.json').write_text(json.dumps(src));(dr/'camera.json').write_text(json.dumps(dict(key=k,worker_sha256=c['worker_sha256'],pitch_deg=float(deg(pitch)),origin='L_Eye/R_Eye midpoint',orientation='constant in world, no hand tracking',frames=n)))
    return k
if __name__=='__main__':
    keys=[k for row in read(dest/'index.json') if (k:=gaze(row))];ar=dest/'eyes-input.tar'
    with tarfile.open(ar,'w') as t:
        for k in keys:
            for nm in ('input.json','extrinsics.npz','camera.json'):t.add(dest/k/'eyes'/nm,k+'/eyes/'+nm)
    with ar.open('rb') as f:subprocess.run(['ssh','-o','ControlPath=/tmp/a1-full-%C','aliyun','mkdir -p '+remote+'/eye-review && cd '+remote+'/eye-review && tar xf -'],stdin=f,check=True)
    print(len(keys))
