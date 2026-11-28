from pathlib import Path
import json,sys,numpy as np
root=Path(__file__).resolve().parent;run=root.parent;sys.path.insert(0,str(run/'a1-slender-grip'));from audit import fk
h=np.load(run/'human41/output/worker-mocap-prior.npz');names=[v.split('/')[-1] for v in h['names']]
for row in json.loads((root/'batch.json').read_text()):
 k=row['key'];c=row['config'];z=np.load(c['views'][row['recorded_view']]['input']['worker']);g=fk(z['local'],h['parents'],z['world_transform']);ca=np.load(run/'a1-camera-release/published'/k/'front/extrinsics.npz');T=ca['T_camera_cv_from_world'];K=ca['K_fx_fy_cx_cy']
 def get(n):return g[:,names.index(n),:3,3]
 lr=get('R_Upperarm')-get('L_Upperarm');mid=(get('R_Upperarm')+get('L_Upperarm'))/2;lr/=np.linalg.norm(lr,axis=1)[:,None];out={}
 for s in 'LR':
    sh,el,w=[get(s+'_'+name) for name in ['Upperarm','Forearm','Hand']];d=w-sh;t=np.clip(((el-sh)*d).sum(1)/np.maximum((d*d).sum(1),1e-8),0,1)
    sign=1 if s=='L' else -1
    inside=((el-(sh+t[:,None]*d))*lr).sum(1)*sign*1000
    cross=((el-mid)*lr).sum(1)*sign*1000
    a=el-sh;b=w-el;bend=np.rad2deg(np.arccos(np.clip((a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-8),-1,1)))
    B=np.stack([sh,el,w],1);proj=B@T[:,:3,:3].transpose(0,2,1)+T[:,None,:3,3];uv=proj[:,:,:2]/proj[:,:,2:]*K[:,None,:2]+K[:,None,2:]
    out[s+'uv']=uv.astype('f');out[s+'in']=inside;out[s+'cross']=cross;out[s+'bend']=bend
 (root/'arm').mkdir(exist_ok=True);np.savez_compressed(root/'arm'/(k+'.npz'),**out)
