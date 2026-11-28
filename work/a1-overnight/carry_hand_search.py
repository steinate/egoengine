"""Fit wrist placement and individual native fingers together against a free object's recorded carry."""
from rollout_contact import reskin,rig
from rollout_grip import *
from scipy.spatial import ConvexHull
from scipy.ndimage import gaussian_filter1d
V='overnight_carry_hand'
def unit(p):return p/np.maximum(np.linalg.norm(p,axis=-1,keepdims=True),1e-9)
def align(a,b):
    c=np.cross(a,b);length=np.linalg.norm(c,axis=1);dot=np.einsum('ij,ij->i',a,b);axis=c/np.maximum(length[:,None],1e-9)
    return R.from_rotvec(axis*np.arctan2(length,dot)[:,None]).as_matrix()
def arm(x,gs,s,goal):
    upper,elbow,wr=[names.index(s+'_'+name) for name in ('Upperarm','Forearm','Hand')]
    sh,E,W=[gs[:,n,:3,3] for n in (upper,elbow,wr)];a=unit(W-sh);b=unit(goal[:,:3,3]-sh);l=np.linalg.norm(E-sh,axis=1);m=np.linalg.norm(W-E,axis=1);dist=np.clip(np.linalg.norm(goal[:,:3,3]-sh,axis=1),abs(l-m)+1e-6,l+m-1e-6)
    pole=(align(a,b)@unit(E-sh-a*np.sum((E-sh)*a,axis=1,keepdims=True))[:,:,None])[:,:,0];u=(l*l-m*m+dist*dist)/(2*dist);dest=sh+b*dist[:,None];el=sh+b*u[:,None]+np.sqrt(np.maximum(0,l*l-u*u))[:,None]*pole
    def basis(v,y):
        v=unit(v);n=unit(np.cross(v,y));return np.stack((v,n,np.cross(v,n)),axis=-1)
    A=basis(el-sh,dest-el)@basis(E-sh,W-E).transpose(0,2,1);U=A@gs[:,upper,:3,:3];F=align(unit((A@(W-E)[:,:,None])[:,:,0]),unit(dest-el))@A@gs[:,elbow,:3,:3];sel=np.max(abs(goal-gs[:,wr]),axis=(1,2))>1e-7
    for bone,val in [(upper,gs[:,prior['parents'][upper],:3,:3].transpose(0,2,1)@U),(elbow,U.transpose(0,2,1)@F),(wr,F.transpose(0,2,1)@goal[:,:3,:3])]:x[sel,bone,:3,:3]=val[sel]
def pose(x,G,T,side,param,wgt,center):
    wr=names.index(side+'_Hand');W=G[:,wr];ww=W.copy();pivot=(T[:,:3,:3]@center[:,None])[:,:,0]+T[:,:3,3]
    rot=R.from_rotvec((T[:,:3,:3]@(param[11:14]*wgt[:,None])[:,:,None])[:,:,0]).as_matrix()
    ww[:,:3,:3]=rot@W[:,:3,:3];ww[:,:3,3]=pivot+(rot@(W[:,:3,3]-pivot)[:,:,None])[:,:,0]+(T[:,:3,:3]@(param[8:11]*wgt[:,None])[:,:,None])[:,:,0]
    arm(x,G,side,ww);apply_digits(x,side,param[:8],wgt)
def fit_event(k,j,src,p,meta):
    z=dict(np.load(src));model=dict(np.load(p));l,r=meta['frames'];n=r-l;s=meta['sides'][0];sk=rig(s);T=model['T'];model['initial_object_twist']=twist(T);mass=.05
    asset=ART/'asset_mass'/(k+'.json')
    if asset.is_file():
        body=json.loads(asset.read_text())['values'].get(meta['object'])
        if body and len(body['bodies'])==1:mass=body['bodies'][0]['mass_kg']
    model['mass']=np.array(mass);x0=z['local'][l:r];wt=z['world_transform'];world=wt if wt.ndim==2 else wt[l:r];g=fk(x0,prior['parents'],world);hulls=[ConvexHull(model[t]).equations for t in model if t.startswith('obj_')];center=np.median(np.concatenate([model[t] for t in model if t.startswith('obj_')]),axis=0)
    # Signed distance to support planes of the union is a cheap acquisition score; final pass is native CAD and dynamics.
    def sd(p):
        return np.min(np.stack([(p@h[:,:3].T+h[:,3]).max(1) for h in hulls]),axis=0)
    ids=np.unique(np.linspace(0,n-1,3,dtype=int));tips=np.concatenate([ix[::3] for ix in sk.tip]);splits=np.cumsum([len(ix[::3]) for ix in sk.tip])[:-1]
    def make(par,f):
        xx=x0[f].copy();pose(xx,g[f],T[f],s,par,np.ones(len(f)),center);return fk(xx,prior['parents'],world if world.ndim==2 else world[f])
    def native(par):
        gg=make(par,ids);score=0.;maxin=0.
        for ii,f in enumerate(ids):
            points=sk.points(gg[ii])*.001;local=(points-T[f,:3,3])@T[f,:3,:3];ds=1000*sd(local[tips]);cuts=np.split(ds,splits);m=[np.partition(abs(gap-.35),2)[2] for gap in cuts]
            order=np.diff([points[d].mean(0) for d in sk.tip[1:]],axis=0)@unit(gg[ii,names.index(s+'_Pinky1'),:3,3]-gg[ii,names.index(s+'_Index1'),:3,3]);penalty=1000*max(0.,-.0005-order.min())
            inward=max(0.,-min(sd(local[::8]))*1000);maxin=max(maxin,inward);score=max(score,m[0]+sorted(m[1:])[0]+.3*sorted(m[1:])[1]+penalty*12+3*max(0.,inward-2.5))
        return float(score),maxin
    def rollout(par,nf):
        f=np.arange(nf);mm=clip_probe(model,0,nf);pp=reskin(mm,make(par,f),sk,s,nf//2);return module.simulate(pp,stage='hold')
    scale=np.r_[np.deg2rad([13,14,13,13,13,7,7,4]),[.009,.009,.009],np.deg2rad([13,13,13])]
    rng=qmc.Sobol(14,scramble=True,seed=817+j);draw=rng.random_base2(9)*2-1
    baseline=rollout(np.zeros(14),n);history=[];parents=[np.zeros(14)];best=(grade(baseline),np.zeros(14),baseline)
    for round0 in range(2):
        nums=[]
        for i,p0 in enumerate(draw):
            par=parents[i%len(parents)]+p0*scale*(1. if round0==0 else .42);val,inward=native(par);nums.append((val,par,inward))
        pool=sorted(nums,key=lambda a:a[0])[:32];tries=[]
        for geom,par,inside in pool:
            short=rollout(par,min(n,23));tries.append((grade(short)+geom*.65,par,geom))
        for _,par,geom in sorted(tries,key=lambda v:v[0])[:8]:
            test=rollout(par,n);val=grade(test)+geom*.45;history.append(dict(params=par.tolist(),loss=val,geometry=geom,result=test))
            if val<best[0] and test['max_carry_error_mm']<=max(baseline['max_carry_error_mm']+2.,18.) and (not baseline['passed'] or test['passed']):best=(val,par,test)
        parents=[np.array(v['params']) for v in sorted(history,key=lambda h:h['loss'])[:5]]
    return dict(side=s,event=j,airborne=[l,r],params=best[1].tolist(),center=center.tolist(),mass_kg=mass,model_object=meta['object'],parent=baseline,best=best[2],search=history)
def process(job):
    k,v=job;d=ART/'airborne'/v/k;files=sorted(d.glob('*/probe.npz'));p0=json.loads(files[0].with_name('meta.json').read_text());src=source(k,v,p0['worker']);z=dict(np.load(src));x=z['local'].copy();G=fk(x,prior['parents'],z['world_transform']);fr=np.arange(len(x));plan=json.loads((ART/'manifest.json').read_text())[k];events=[];done=set()
    for p in files:
        meta=json.loads(p.with_name('meta.json').read_text());j=meta['event'];token=(meta['object'],tuple(meta['frames']),tuple(meta['sides']))
        if token in done:continue
        done.add(token);tmp=ART/'carry_hand_tests'/k/(str(j)+'.json');tmp.parent.mkdir(exist_ok=True,parents=True)
        if tmp.exists() and json.loads(tmp.read_text()).get('parent_sha256')==sha(src):rec=json.loads(tmp.read_text())
        else:
            rec=fit_event(k,j,src,p,meta);rec.update(parent_sha256=sha(src),probe_sha256=sha(p));tmp.write_text(json.dumps(rec))
        base=rec['parent'];eligible=[item for item in rec['search'] if item['result']['max_carry_error_mm']<=max(base['max_carry_error_mm']+2.,18.) and (not base['passed'] or item['result']['passed'])]
        winner=min(eligible,key=lambda v:v['loss']) if eligible else None
        if winner and winner['loss']<grade(base):rec.update(params=winner['params'],best=winner['result'])
        else:rec.update(params=[0.]*14,best=base)
        events.append(rec);e=plan['events'][j]['window'];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));l,r=meta['frames'];tr=np.load(p)['T'];hold=tr[np.clip(fr-l,0,r-l-1)]
        smooth=lambda t:np.clip(t,0,1)**2*(3-2*np.clip(t,0,1));weight=smooth((fr-a+14)/14)*smooth((b+12-fr)/13);pose(x,G,hold,rec['side'],np.array(rec['params']),weight,np.array(rec['center']))
        print(k,j,'carry',rec['parent']['max_carry_error_mm'],rec['best']['max_carry_error_mm'],rec['best']['max_carry_rotation_deg'],rec['best']['passed'],flush=True)
    dest=ART/V/k;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x));(dest/'config.json').write_text(json.dumps(dict(key=k,parent=v,parent_sha256=sha(src),worker_sha256=sha(dest/'worker.npz'),solver_sha256=sha(Path(__file__)),events=events)))
    remote=ROOT+'/../a1-all-grasps/'+V+'/'+k;subprocess.run(SSH+['mkdir -p '+remote],check=True);subprocess.run(['scp','-q','-o','ControlPath=/tmp/a1-overnight-%C',str(dest/'worker.npz'),str(dest/'config.json'),'aliyun:'+remote+'/'],check=True)
    subprocess.run(SSH+['cd '+ROOT+' && bash ../a1-contact-refit/offline.sh rollout_check.py '+k+' '+V],check=True)
def safe(job):
    try:process(job)
    except Exception:
        import traceback
        (ART/(job[0]+'.carry-search-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    priority=['sort_the_rubbish_1l1r','single_pick_right_arm','stack_the_boxes_left_right','stack_the_boxes_right_left','recovery_pick_objects_right_arm','organize_the_brushes','collect_the_shoes','sort_the_rubbish_2l2r','organize_the_alarm_clocks','heat_the_food_in_the_microwave']
    jobs=[]
    for k in priority:
        opts={}
        for p in ART.glob('airborne/*/'+k+'/*/result.json'):
            rec=json.loads(p.read_text());v=rec['variant']
            if v=='before' or v==V:continue
            opts.setdefault(v,[]).append(grade(rec['trials']['0.05-0.65']))
        if opts:jobs.append((k,min(opts,key=lambda v:np.mean(opts[v])+100*(max(map(len,opts.values()))-len(opts[v])))))
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,jobs))
