"""Search bounded native finger actions using free-object rollout evidence, with the original wrist and scene."""
from pathlib import Path
import os,json,hashlib,subprocess,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.stats import qmc
from sync import ART,HERE,ROOT,SSH
from airborne_speed import twist
sys.path.insert(0,str(HERE.parent/'a1-all-grasps'))
from passive_local import module
sys.path.insert(0,str(HERE.parent/'a1-slender-grip'))
from audit import fk,DIGITS
prior=dict(np.load(ART.parent/'a1-renderpeople-sample/prior.npz'));names=[n.split('/')[-1] for n in prior['names']]
fine=os.environ.get('A1_ROLLOUT_FINE')=='1'
variant='overnight_rollout_fine' if fine else 'overnight_rollout'
suffix='_fine' if fine else ''
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source(k,v,expected):
    candidates=[ART/'media'/v/k/'worker.npz',ART/v/k/'worker.npz',ART/'rollout_input'/v/k/'worker.npz']
    for path in candidates:
        if path.is_file() and sha(path)==expected:return path
    path=ART/'rollout_input'/v/k/expected/'worker.npz';path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_file() and sha(path)==expected:return path
    import tempfile
    with tempfile.NamedTemporaryFile(dir=path.parent) as f:
        subprocess.run(['scp','-q','-o','ControlPath=/tmp/a1-overnight-%C','aliyun:'+ROOT+'/../a1-all-grasps/'+v+'/'+k+'/worker.npz',f.name],check=True)
        if sha(Path(f.name))!=expected:raise ValueError(f'{k}/{v}: passive rig no longer matches remote motion')
        path.write_bytes(Path(f.name).read_bytes())
    return path
def apply_digits(x,side,angle,blend):
    direction=1 if side=='R' else -1
    for d,digit in enumerate(DIGITS):
        curl=angle[d]*direction
        for j,weight in enumerate((.40,1.,.70),1):
            joint=names.index(side+'_'+digit+str(j));rv=np.zeros((len(x),3));rv[:,2]=curl*weight*blend
            if j==1:
                if d==0:rv[:,0]=angle[5]*blend;rv[:,1]=angle[6]*blend
                else:rv[:,0]=angle[7]*direction*(d-2.5)*blend
            x[:,joint,:3,:3]=x[:,joint,:3,:3]@R.from_rotvec(rv).as_matrix()
def clip_probe(z,i,j):
    n=len(z['T']);r={k:(v[i:j].copy() if (k=='T' or k.startswith(('after_pos_','after_rot_'))) and v.shape[0]==n else v) for k,v in z.items()};r.update(b=np.array(0),e=np.array(j-i));return r
def calc(local,world,G,side,par,orig):
    dx=local.copy();apply_digits(dx,side,par,np.ones(len(dx)));g=fk(dx,prior['parents'],world);z=dict(orig)
    for nm in (k[8:] for k in z if k.startswith('after_g_')):
        j=names.index(nm);Q=g[:,j,:3,:3]@G[:,j,:3,:3].transpose(0,2,1)
        p=z['after_pos_'+nm];z['after_pos_'+nm]=g[:,j,:3,3]+(Q@(p-G[:,j,:3,3])[:,:,None])[:,:,0];z['after_rot_'+nm]=Q@z['after_rot_'+nm]
    return z
def grade(res):
    # Logarithmic translation limits domination by meters of free fall after a loss of grasp.
    return 26*np.log1p(res['max_carry_error_mm']/10)+.5*res['max_carry_rotation_deg']+45*(1-res['contact_fraction'])+.3*max(0,res['peak_normal_per_contact_N']-12)
def solve_event(k,v,j,raw,worker,offset):
    record=np.load(worker);scene0=dict(np.load(raw));a,b=int(scene0['b']),int(scene0['e']);scene0=clip_probe(scene0,a,b);n=len(scene0['T']);first=offset+a
    side=next(x[8] for x in scene0 if x.startswith('after_g_'))
    loc=record['local'][first:first+n];world=record['world_transform'];world=world if world.ndim==2 else world[first:first+n]
    if len(loc)!=n:raise ValueError('frame mapping')
    G=fk(loc,prior['parents'],world);draws=qmc.Sobol(8,scramble=True,seed=511+j).random_base2(7);scale=np.deg2rad([14,14,13,13,13,8,9,5])
    shortlist=[]
    def scoring(par,period):
        sc=calc(loc[:period],world if world.ndim==2 else world[:period],G[:period],side,par,clip_probe(scene0,0,period))
        sc['initial_object_twist']=twist(scene0['T']);r=module.simulate(sc,stage='hold');return grade(r)+.7*np.linalg.norm(par),r
    baseline=scoring(np.zeros(8),n)[1]
    if fine:
        earlier=json.loads((ART/'rollout_trials'/k/(str(j)+'.json')).read_text())
        assert earlier['parent_sha256']==sha(worker)
        elites=sorted(earlier['full_rollouts'],key=lambda h:h['grade'])[:3]
        centers=np.array([h['params_rad'] for h in elites])
        perturb=qmc.Sobol(8,scramble=True,seed=419+j).random_base2(8)*2-1
        proposed=np.vstack((np.zeros(8),centers,np.clip(centers[np.arange(256)%3]+perturb*scale*(.18+.17*(np.arange(256)%2)[:,None]),-1.25*scale,1.25*scale)))
    else:
        proposed=np.vstack((np.zeros(8),(2*draws-1)*scale))
    for par in proposed:
        val,_=scoring(par,min(n,20));shortlist.append((val,par))
    finalists=sorted(shortlist,key=lambda p:p[0])[:36 if fine else 10]
    if fine:
        middle=[(scoring(p,min(n,90))[0],p) for _,p in finalists]
        finalists=sorted(middle,key=lambda p:p[0])[:16]+[(0,p) for p in centers]
    best=None;hist=[]
    for _,par in finalists+[(0,np.zeros(8))]:
        val,r=scoring(par,n);hist.append(dict(params_rad=par.tolist(),grade=val,trial=r))
        if fine and r['max_carry_error_mm']>max(baseline['max_carry_error_mm']*1.05,baseline['max_carry_error_mm']+2.):continue
        if best is None or val<best[0]:best=(val,par,r)
    return dict(event=j,side=side,start=first,end_exclusive=first+n,scope='conditional carry from recorded pose and velocity',params_rad=best[1].tolist(),full_rollouts=hist,screened=len(proposed),parent_trial=baseline)

def run_task(job):
    k,v,kind=job
    if kind=='airborne':paths=sorted((ART/kind/v/k).glob('*/probe.npz'))
    else:paths=[ART/kind/v/k/'probe.npz']
    if not paths or not all(p.is_file() for p in paths):return
    events=[];m=json.loads((ART/'manifest.json').read_text())[k]
    for i,p in enumerate(paths):
        j=int(p.parent.name) if kind=='airborne' else 0;meta=json.loads(p.with_name('meta.json').read_text());worker=source(k,v,meta.get('worker',meta.get('worker_sha256')));offset=meta['frames'][0] if kind=='airborne' else 0
        dest=ART/('rollout_trials'+suffix)/k/(str(j)+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and json.loads(dest.read_text()).get('parent_sha256')==sha(worker):rec=json.loads(dest.read_text())
        else:
            rec=solve_event(k,v,j,p,worker,offset);rec.update(parent_sha256=sha(worker),probe_sha256=sha(p));dest.write_text(json.dumps(rec))
        events.append(rec);print('fitted',k,j,flush=True)
    z=dict(np.load(worker));x=z['local'].copy();fr=np.arange(len(x));smooth=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1))
    for rec in events:
        e=m['events'][rec['event']]['window'];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));mix=smooth((fr-a+12)/12)*smooth((b+11-fr)/12)
        apply_digits(x,rec['side'],np.asarray(rec['params_rad']),mix)
    dest=ART/('rollout_pose'+suffix)/k;dest.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x));payload=dict(key=k,parent=v,parent_sha256=sha(worker),worker_sha256=sha(dest/'worker.npz'),solver_sha256=sha(Path(__file__)),events=events,passive_approximation='candidate phalanx hulls rigidly transported by each native bone; re-export and retest exact hand after fitting')
    (dest/'config.json').write_text(json.dumps(payload));remote=ROOT+'/../a1-all-grasps/'+variant+'/'+k;subprocess.run(SSH+['mkdir -p '+remote],check=True)
    subprocess.run(['scp','-q','-o','ControlPath=/tmp/a1-overnight-%C',str(dest/'worker.npz'),str(dest/'config.json'),'aliyun:'+remote+'/'],check=True)
    subprocess.run(SSH+['cd '+ROOT+' && bash ../a1-contact-refit/offline.sh rollout_check.py '+k+' '+variant],check=True)
if __name__=='__main__':
    jobs=[('insert_the_flower_in_vase_right_arm','overnight_material','passive'),('collect_the_shoes','overnight_load','airborne'),('sort_the_rubbish_1l1r','overnight_compliant_carry','airborne'),('organize_the_brushes','overnight_finger_track','airborne'),('insert_the_markpen_in_penholder_left_arm','overnight_polish','passive'),('hang_the_cup_on_rack_left_arm','overnight_finger_track','passive')]
    if fine:jobs=[j for j in jobs if j[0].startswith(('insert_the_flower','sort_the_rubbish','insert_the_markpen','hang_the_cup'))]
    with ProcessPoolExecutor(3) as p:list(p.map(run_task,jobs))
