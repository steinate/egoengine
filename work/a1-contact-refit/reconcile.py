"""Use independent per-event measurements to retain improvements and restore verified source segments."""
import json,sys,shutil,hashlib
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d,minimum_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation as R
from polish import sets,dynamics,sha,read
from swivel import resolve
root=Path(__file__).resolve().parent;run=root.parent;first=run/'a1-contact-refit';base=run/'a1-grasp-audit-1126'
sys.path.insert(0,str(run/'a1-slender-grip'));from audit import fk
prior=np.load(run/'human41/output/worker-mocap-prior.npz');names=[s.split('/')[-1] for s in prior['names']]
def weights(folder,k,s,n):
    arr=np.zeros(n)
    def mark(rr,c):
        for a,b in rr:arr[a:b+1]+=c
    measurements=read(folder/'result'/(k+'.json'))['events'];on=read(folder/'onsets'/(k+'.json'))
    body=read(folder/'body'/(k+'.json'));tab=read(folder/'tablemesh'/(k+'.json'));mark(tab.get(s,[]),4)
    for part in ['hand','forearm']:mark(body[s+part]['ranges'],5)
    housing=folder/'housing'/(k+'.json');house=read(housing)['events'] if housing.exists() else [{}]*len(on)
    for e,t,h in zip(measurements,on,house):
        if e['side']!=s:continue
        for key,weight in [('penetr',6),('gap',11),('two_gap',3),('elbow',4),('out',1)]:mark(e[key],weight)
        mark(t.get('early',[]),14);mark(h.get('ranges',[]),6)
    return arr
def run_one(row):
    k=row['key'];cfg=read(first/'smooth'/k/'config.json');src=Path(cfg['refit']['baseline_worker']);srcd=dict(np.load(src));x=srcd['local'].copy();cur=np.load(first/'smooth'/k/'worker.npz')['local']
    dest=root/'smooth'/k;dest.mkdir(parents=True,exist_ok=True);stats={};corrections={}
    for s in 'LR':
        ix=[j for j in sets['arm']+sets['digits'] if names[j].startswith(s+'_')]
        old,new=[weights(d,k,s,len(x)) for d in (base,first)]
        if k=='pick_the_package_on_conveyor' and s=='L':
            g=fk(x,prior['parents'],srcd['world_transform']);shape=np.load(run/'a1-body-contact/shape.npz');cam=np.load(run/'a1-camera-release/published'/k/row['recorded_view']/'extrinsics.npz')['T_world_from_camera_cv'][:,:3,3]
            a,b=resolve(x,g,prior,s,shape,cam);corrections[s+'swivel']=a;corrections[s+'roll']=b;stats[s]={'jacket_envelope':True};continue
        score=gaussian_filter1d(old-new,3)
        # Two-state shortest path avoids alternating source and candidate in neighbouring frames.
        prev=np.zeros(2);back=[]
        for cost in score:
            z=prev[:,None]+np.array([[0,9],[9,0]]);j=z.argmin(0);prev=z[j,[0,1]]+[.055,cost*-1];back.append(j)
        state=prev.argmin();path=[]
        for j in back[::-1]:path.append(state);state=j[state]
        w=gaussian_filter1d(np.array(path[::-1],float),3,mode='nearest')
        # A hand with no measured gain should preserve its grasp and use only mild damping.
        ids=np.array(ix);oldR=x[:,ids,:3,:3].copy();q0=R.from_matrix(oldR.reshape(-1,3,3)).as_quat().reshape(len(x),len(ix),4)
        sign=np.where((q0[1:]*q0[:-1]).sum(2)<0,-1,1).cumprod(0);q0[1:]*=sign[:,:,None]
        mild=R.from_quat(gaussian_filter1d(q0,.8,axis=0,mode='nearest').reshape(-1,4)).as_matrix().reshape(oldR.shape)
        delta=R.from_matrix((mild.swapaxes(-1,-2)@cur[:,ids,:3,:3]).reshape(-1,3,3)).as_rotvec().reshape(len(x),len(ix),3)
        x[:,ids,:3,:3]=mild@R.from_rotvec((delta*w[:,None,None]).reshape(-1,3)).as_matrix().reshape(oldR.shape)
        corrections[s+'weight']=w;stats[s]={'source_frames':int(np.sum(w<.05)),'candidate_frames':int(np.sum(w>.95))}
    np.savez_compressed(dest/'corrections.npz',**corrections);srcd['local']=x;np.savez_compressed(dest/'worker.npz',**srcd);hashout=sha(dest/'worker.npz')
    cfg['refit']['pass2']={'parent_sha256':cfg['motion']['sha256'],'solver_sha256':sha(__file__),'swivel_sha256':sha(Path(__file__).with_name('swivel.py')),'corrections_sha256':sha(dest/'corrections.npz'),'side':stats}
    cfg['motion']['sha256']=hashout;cfg['refit']['polish']['after']=dynamics(x)
    for v in [row['recorded_view'],'front']:
        d=dest/v;d.mkdir(exist_ok=True);info=cfg['views'][v];info['input']=dict(info['input'],worker=str(dest/'worker.npz'),worker_sha256=hashout);(d/'input.json').write_text(json.dumps(info['input']));shutil.copy2(first/'smooth'/k/v/'extrinsics.npz',d/'extrinsics.npz')
    (dest/'config.json').write_text(json.dumps(cfg,ensure_ascii=False))
if __name__=='__main__':
    for r in read(base/'batch.json'):
        k=r['key'];score=first/'scores'/(k+'.json')
        if not score.exists() or (root/'smooth'/k/'config.json').exists():continue
        a=read(score)
        if a['rejections'] or k=='sort_the_rubbish_1l2r':run_one(r)
