"""Screen sampled finger controls on native finger pads before simulating new phalanx colliders."""
from rollout_grip import *
from audit import Skin,field_data
from scipy.spatial import ConvexHull
from scipy.ndimage import map_coordinates
from scipy.special import expit
from itertools import combinations
variant='overnight_rollout_contact'
def rig(s):return Skin(ART.parent/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),prior,s)
def data(k,obj):
    p=ART.parent/'a1-slender-grip/a1-hoi-quality'/k/'objects'/obj/'field.npz'
    if not p.exists():
        p=ART/'contact_fields'/k/(obj+'.npz');p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():subprocess.run(['scp','-q','-o','ControlPath=/tmp/a1-overnight-%C','aliyun:'+ROOT+'/../a1-hoi-quality/'+k+'/objects/'+obj+'/field.npz',str(p)],check=True)
    return field_data(p)
def reskin(z,gs,sk,side,mid):
    model=dict(z);indices=sk.bones[sk.coeff[:,:,3].argmax(1)]
    P=(sk.coef@gs[:,sk.bones,:3,:].transpose(0,1,3,2).reshape(len(gs),-1,3))
    for nm in [s[8:] for s in model if s.startswith('after_g_') and s[8]==side]:
        cloud=P[:,indices==names.index(nm)];pos=cloud.mean(1);dv=cloud-pos[:,None];ref=dv[mid]
        u,_,vt=np.linalg.svd(ref.T@dv);u[:,:,-1]*=np.linalg.det(u@vt)[:,None]
        model['after_g_'+nm]=ref[ConvexHull(ref).vertices];model['after_pos_'+nm]=pos;model['after_rot_'+nm]=(u@vt).transpose(0,2,1)
    return model
def run(job):
    k,v=job;raw=ART/'passive'/v/k/'probe.npz';meta=json.loads(raw.with_name('meta.json').read_text());src=source(k,v,meta['worker_sha256'])
    z=dict(np.load(src));zz=dict(np.load(raw));a,b=int(zz['b']),int(zz['e']);side=meta['active_side'];sk=rig(side);n=b-a;scene=clip_probe(zz,a,b);scene['initial_object_twist']=twist(scene['T'])
    obj=json.loads((ART/'manifest.json').read_text())[k]['events'][0]['window']['object'];T,sdf=data(k,obj);assert np.allclose(T[a:b],scene['T'])
    loc=z['local'][a:b];w=z['world_transform'];world=w if w.ndim==2 else w[a:b];ids=np.unique(np.linspace(0,n-1,4,dtype=int));fingers=np.concatenate(sk.tip);ends=np.cumsum([len(i) for i in sk.tip])[:-1]
    def pose(rot,idx):
        part=loc[idx].copy();apply_digits(part,side,rot,np.ones(len(idx)));return fk(part,prior['parents'],world if world.ndim==2 else world[idx])
    def metrics(angle):
        gg=pose(angle,ids);pairs=[];depth=[];reverse=[]
        for j,f in enumerate(ids):
            g=gg[j];p=sk.points(g);pts=(p-scene['T'][f,:3,3]*1000)@scene['T'][f,:3,:3];ds=sdf(pts);depth.append(max(0.,-np.min(ds)))
            pc=pts[fingers];dist=ds[fingers];grad=np.column_stack([(sdf(pc+ax*.3)-sdf(pc-ax*.3))/.6 for ax in np.eye(3)])
            normal=grad/np.maximum(1e-6,np.linalg.norm(grad,axis=1)[:,None]);arr=np.split(np.arange(len(pc)),ends);patches=[]
            for pad in arr:
                best=pad[np.argsort(abs(dist[pad]-.5))[:7]];patches.append((np.mean(abs(dist[best]-.5)),normal[best].mean(0)))
            d0,n0=patches[0];multi=min(max(gap,d0)+5*max(0.,.32+nr@n0) for gap,nr in patches[1:]);pairs.append(multi)
            tips=[p[d].mean(0) for d in sk.tip[1:]];lat=g[names.index(side+'_Pinky1'),:3,3]-g[names.index(side+'_Index1'),:3,3];lat/=np.linalg.norm(lat);reverse.append(min(np.diff(tips,axis=0)@lat))
        return np.array([max(pairs),max(depth),min(reverse)])
    base=metrics(np.zeros(8));rng=qmc.Sobol(8,scramble=True,seed=229);draw=rng.random_base2(10)*2-1
    sc=np.deg2rad([6,6,8,6,5,5,5,3]);previous=ART/'rollout_trials_fine'/k/'0.json'
    center=np.array(json.loads(previous.read_text())['params_rad']) if previous.exists() else np.zeros(8)
    proposed=np.r_[np.zeros((1,8)),draw*sc+center*(np.arange(len(draw))%4)[:,None]/3.]
    rows=[]
    for par in proposed:
        m=metrics(par)
        if m[0]>min(3.25,max(1.5,base[0]+.45)) or m[1]>max(3.3,base[1]+.3) or m[2]<min(-.3,base[2]-.3):continue
        rows.append((par,m))
    if not rows:rows=[(np.zeros(8),base)]
    guess=[]
    for par,metric in rows:
        ix=np.arange(min(25,n));part=clip_probe(scene,0,len(ix));sq=reskin(part,pose(par,ix),sk,side,len(ix)//2)
        r=module.simulate(sq,stage='hold');guess.append((grade(r)+2*metric[0]+metric[1],par))
    candidates=sorted(guess,key=lambda a:a[0])[:16]+[(0,np.zeros(8))];history=[]
    for _,par in candidates:
        g=pose(par,np.arange(n));actual=reskin(scene,g,sk,side,n//2)
        r=module.simulate(actual,stage='hold');m=metrics(par);history.append(dict(params=par.tolist(),cost=grade(r)+2*m[0]+m[1],native_screen=m.tolist(),trial=r))
    best=min(history,key=lambda h:h['cost']);par=np.array(best['params']);x=z['local'].copy();fr=np.arange(len(x));smooth=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1));blend=smooth((fr-a+12)/12)*smooth((b+11-fr)/12);apply_digits(x,side,par,blend)
    d=ART/variant/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg=dict(key=k,parent=v,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(Path(__file__)),screened=len(proposed),eligible=len(rows),base_pad_values=base.tolist(),trials=history,selected=best)
    (d/'config.json').write_text(json.dumps(cfg));print(k,len(rows),best['trial'],flush=True)
    remote=ROOT+'/../a1-all-grasps/'+variant+'/'+k;subprocess.run(SSH+['mkdir -p '+remote],check=True)
    subprocess.run(['scp','-q','-o','ControlPath=/tmp/a1-overnight-%C',str(d/'worker.npz'),str(d/'config.json'),'aliyun:'+remote+'/'],check=True)
    subprocess.run(SSH+['cd '+ROOT+' && bash ../a1-contact-refit/offline.sh rollout_check.py '+k+' '+variant],check=True)
if __name__=='__main__':
    jobs=[('insert_the_flower_in_vase_right_arm','overnight_material'),('insert_the_markpen_in_penholder_left_arm','overnight_polish'),('hang_the_cup_on_rack_left_arm','overnight_finger_track')]
    with ProcessPoolExecutor(3) as p:list(p.map(run,jobs))
