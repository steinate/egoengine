"""Resolve self-contact while preserving per-hand world grasp anchors and limiting native joint rotation."""
import sys
from pathlib import Path
from polish import read,sha,dynamics,sets
from mocap_arm import package_fit
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation as R
from scipy import sparse
import numpy as np,shutil,json
root=Path(__file__).resolve().parent;run=root.parent;base=run/'a1-grasp-audit-1126';first=run/'a1-contact-refit'
sys.path.insert(0,str(run/'a1-slender-grip'));from audit import fk
h=np.load(run/'human41/output/worker-mocap-prior.npz');names=[n.split('/')[-1] for n in h['names']];shape=np.load(run/'a1-body-contact/shape.npz')
mat={s+part:sparse.load_npz(run/'a1-body-contact'/(s+part+'.npz'))[::8] for s in 'LR' for part in ('hand','forearm')}
def blend(a,b,w):
    return a@R.from_rotvec(w[:,None]*R.from_matrix(a.swapaxes(-1,-2)@b).as_rotvec()).as_matrix()
def fit(r,source_folder):
    k=r['key'];view=r['recorded_view'];meta=r['config']['views'][view]['input'];cfg=read(first/'smooth'/k/'config.json');src=Path(meta['worker']) if source_folder==base.name else run/source_folder/'smooth'/k/'worker.npz'
    if src!=Path(meta['worker']):cfg=read(src.with_name('config.json'))
    data=dict(np.load(src));old=data['local'];n=len(old);g=fk(old,h['parents'],data['world_transform']);body=read(run/source_folder/'body'/(k+'.json'));cams=np.load(run/'a1-camera-release/published'/k/view/'extrinsics.npz')['T_world_from_camera_cv'][:,:3,3]
    weight={};event=r['config']['interaction_windows'];torso=names.index('Spine02');active={};z=shape['z'];norm=np.array([np.cos(np.arange(20)*np.pi/10),np.sin(np.arange(20)*np.pi/10)])
    for s in 'LR':
        weight[s]=np.zeros(n);active[s]=np.zeros(n)
        for ev in read(run/source_folder/'result'/(k+'.json'))['events']:
            if ev['side']==s:
                for a,b in ev['elbow']:weight[s][max(0,a-11):min(n,b+12)]=1
        for jj in ['hand','forearm']:
            for a,b in body[s+jj]['ranges']:weight[s][max(0,a-15):min(n,b+15)]=1
        weight[s]=gaussian_filter1d(maximum_filter1d(weight[s],23),6,mode='nearest')
        for ev in event:
            if ev['side'][0].upper()==s:active[s][max(0,ev.get('start',ev.get('begin'))-15):min(n,ev.get('end_exclusive',ev.get('end'))+15)]=1
        active[s]=gaussian_filter1d(active[s],5,mode='nearest')
    ramp=np.maximum(weight['L'],weight['R']);sample=np.unique(np.r_[np.arange(0,n,5),n-1])
    def pose(shift,ids):
        x=old[ids].copy();dr=ramp[ids,None]*shift;x[:,0,:3,3]+=dr@np.linalg.inv(data['world_transform'][:3,:3]).T
        for s in 'LR':
            w=weight[s][ids];protect=np.maximum(w,ramp[ids]*active[s][ids]) if np.any(shift) else w
            if not protect.any():continue
            sol,_=package_fit(old[ids],g[ids],h,data['world_transform'],cams[ids],shape,shift,ids,s,ramp[ids])
            for joint in ('Upperarm','Forearm','Hand'):
                j=names.index(s+'_'+joint);x[:,j,:3,:3]=blend(old[ids,j,:3,:3],sol[:,j,:3,:3],protect)
        return x
    def score(shift):
        x=pose(shift,sample);G=fk(x,h['parents'],data['world_transform']);depth=[];gaps=[];over=[]
        for s in 'LR':
            wr=names.index(s+'_Hand')
            if active[s][sample].max():gaps.extend(np.linalg.norm(G[:,wr,:3,3]-g[sample,wr,:3,3],axis=1)[active[s][sample]>.98]*1000)
            idx=[names.index(s+'_'+j) for j in ['Upperarm','Forearm','Hand']]
            angles=np.rad2deg(R.from_matrix((h['rest'][idx,:3,:3].swapaxes(-1,-2)@x[:,idx,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(-1,3)
            over.append(np.maximum(angles-[152,158,75],0).max())
            for ff,bone in enumerate(G):
                if not ramp[sample[ff]]:continue
                for part in ('hand','forearm'):
                    pts=mat[s+part]@bone[:,:3,:].transpose(0,2,1).reshape(-1,3);p=(pts-bone[torso,:3,3])@bone[torso,:3,:3]@shape['chest'].T
                    ti=((p[:,2]-z[0])/(z[1]-z[0])).clip(0,len(z)-1.0001);ii=ti.astype(int);a=ti-ii;supp=shape['support'][ii]*(1-a[:,None])+shape['support'][ii+1]*a[:,None]
                    clr=np.maximum.reduce([(p[:,:2]@norm-supp).max(1),z[0]-p[:,2],p[:,2]-z[-1]])
                    depth.append(max(0,-clr.min())*1000)
        return np.max(depth,initial=0)**2+np.mean(np.square(depth))*.7+8*np.max(gaps,initial=0)**2+max(over)**2
    shifts=[np.array(v) for v in [[0,0,0],[.05,-.08,0],[-.05,-.08,0],[.095,-.10,.015],[-.095,-.10,.015],[0,-.12,.025]]]
    vals=[score(sh) for sh in shifts];shift=shifts[np.argmin(vals)];x=pose(shift,np.arange(n))
    # Smooth changes to the redundant axial rotations rather than the task positions.
    for side in 'LR':
        ix=[names.index(side+'_'+j) for j in ('Upperarm','Forearm','Hand')]
        a=x[:,ix,:3,:3];q=R.from_matrix(a.reshape(-1,3,3)).as_quat().reshape(n,3,4);q[1:]*=np.where((q[1:]*q[:-1]).sum(-1)<0,-1,1).cumprod(0)[:,:,None]
        filt=R.from_quat(gaussian_filter1d(q,1.6,axis=0,mode='nearest').reshape(-1,4)).as_matrix().reshape(a.shape)
        for i,bone in enumerate(ix):x[:,bone,:3,:3]=blend(a[:,i],filt[:,i],weight[side])
    data['local']=x;dst=root/'smooth'/k;dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**data)
    cfg['motion']['sha256']=sha(dst/'worker.npz');cfg['refit']={'baseline_worker':meta['worker'],'baseline_sha256':sha(meta['worker']),'method':'原生 Worker 动作近邻先验、肘极点、躯干包络和接触锚点联合筛选','native_prior':{'sha256':sha(run/'human41/output/worker-mocap-prior.npz'),'samples':len(h['local']),'clips':np.unique(h['labels'][:,0]).tolist(),'joints':['Upperarm','Forearm','Hand'],'nearest_pose_weight':100},'parent_worker':str(src),'parent_sha256':sha(src),'stance_m':shift.tolist(),'stance_costs':vals,'solver_sha256':{a:sha(root/a) for a in ['mocap_batch.py','mocap_arm.py','arms.py','swivel.py']},'polish':{'before':dynamics(np.load(meta['worker'])['local']),'after':dynamics(x)}}
    for v in (view,'front'):
        d=dst/v;d.mkdir(exist_ok=True);info=cfg['views'][v];info['input']=dict(info['input'],worker=str(dst/'worker.npz'),worker_sha256=cfg['motion']['sha256']);(d/'input.json').write_text(json.dumps(info['input']));shutil.copy2(first/'smooth'/k/v/'extrinsics.npz',d/'extrinsics.npz')
    (dst/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print('SOLVED',k,flush=True)
keys=read(root/'keys.json')
for row in read(base/'batch.json'):
 if row['key'] in sys.argv[1:]:fit(row,keys[row['key']])
