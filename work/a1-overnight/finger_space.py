"""Separate involved fingers by abduction in their native palm plane, checking the intended contact patch."""
from qualification import *
from lock import R,ease
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
from grade import limits
V='overnight_finger_space'
def order(k,v):
    r=summarize(k,v);return len([q for q in r['geometry_reasons'] if q not in ('指间相交','四指横向指序反转')]),r['miss'],max(r['world_accel_p99'].values())
def solve(k, parent=None, version=V):
    candidates=[p.parent.name for p in (HERE/'scores').glob('*/'+k+'.json') if '指间相交' in read(p)['geometry_reasons'] and p.parent.name!=V]
    if parent is None:
        if not candidates:return
        parent=min(candidates,key=lambda v:order(k,v))
    z=dict(np.load(worker_path(k,parent)));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);row=specs[k];geom=Geometry(run,dict(row['input'],key=k));c=read(folder/parent/(k+'.json'));cfg={};n=len(g)
    for s,items in c['cross'].items():
        if not items:continue
        involved=sorted(set(int(ch) for _,pairs in items for pair in pairs for ch in pair));groups=[(ev,response(k,ev,parent),target_for(geom,ev,z)) for ev in row['windows'] if ev['side'][0].upper()==s]
        sk=skins[s];mask=np.zeros(n);mask[[f for f,_ in items]]=1;ws=gaussian_filter1d(maximum_filter1d(mask,13),2.);ts=np.unique(np.r_[np.linspace(0,n-1,min(n,16),dtype=int),np.asarray(items,dtype=object)[np.linspace(0,len(items)-1,min(len(items),15),dtype=int),0].astype(int)])
        joints=[names.index(s+'_'+dd+'1') for dd in DIGITS];kn=g[:,joints][:,:,:3,3];ends=g[:,[names.index(s+'_'+dd+'3') for dd in DIGITS]][:,:,:3,3];lateral=unit(kn[:,4]-kn[:,1]);axes=unit(np.cross(unit(ends-kn),lateral[:,None,:]));bx=np.array([0,-1.5,-.5,.5,1.5]);best=None;count=0
        for angle in (2.,4.,6.,8.,11.,15.,19.,24.):
            for focus in (True,False):
                for bias in (0.,-.5,.5):
                    par=bx.copy().astype(float);par[1:]+=bias
                    if focus:
                        for t in range(5):
                            if t not in involved:par[t]=0
                    if 0 in involved:par[0]=-1
                    xx=x.copy()
                    for j,h in enumerate(joints):
                        if par[j]==0:continue
                        P=g[:,prior['parents'][h],:3,:3];ax=(P.transpose(0,2,1)@axes[:,j,:,None])[:,:,0];Q=R.from_rotvec(ax*(np.deg2rad(angle*par[j])*ws[:,None])).as_matrix();xx[:,h,:3,:3]=Q@xx[:,h,:3,:3]
                    gg=fk(xx[ts],prior['parents'],z['world_transform']);fail=0;miss=0;minsep=99
                    for j,t in enumerate(ts):
                        pt=sk.points(gg[j]);fail+=len(crossings(pt,sk,gg[j],s))
                        tips=np.stack([pt[ix].mean(0) for ix in sk.tip[1:]])
                        sep=np.min(np.diff(tips,axis=0)@lateral[t]);minsep=min(float(sep),minsep)
                        for ev,mode,tar in groups:
                            if ev.get('start',ev.get('begin'))<=t<ev.get('end_exclusive',ev.get('end')):
                                obj,inv=tar(t);opp,pads,_=contact(pt,sk,obj,inv,mode);miss+=int((pads<2) if mode=='push' else not opp)
                    rel=prior['rest'][joints,:3,:3].transpose(0,2,1)@xx[:,joints,:3,:3];ang=np.rad2deg(R.from_matrix(rel.reshape(-1,3,3)).magnitude().reshape(n,-1))
                    excess=np.maximum(0,ang-[limits(names[j])[0] for j in joints]).max();score=50*fail+40*miss+14*max(0.,-1.5-minsep)+12*excess+angle*.03;count+=1
                    if best is None or score<best[0]:best=(score,xx,angle,focus,bias,fail,miss,excess)
        score,x,angle,focus,bias,fc,mc,ex=best
        cfg[s]=dict(angle=angle,affected_fingers=involved,only_involved=focus,bias=bias,sample_cross=fc,sample_misses=mc,peak_angle_excess=float(ex),attempts=count)
    d=folder/version/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(worker_path(k,parent)),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),native_finger_spread=cfg)))
    evaluate(k,version);assess((version,k));q=summarize(k,version);print(k,parent,q['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.space-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    keys=[k for k in plan if not plan[k]['freeze'] and any('指间相交' in read(f)['geometry_reasons'] for f in (HERE/'scores').glob('*/'+k+'.json'))]
    keys.sort(key=lambda k:0 if 'microwave' in k or 'fold' in k else 1)
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,keys))
