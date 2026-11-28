"""Select reachable pinches on the native meshes and apply them before recorded lift."""
from pathlib import Path
import sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'a1-all-grasps'))
from lock import *
from parcel_contact_smooth import mix,average_rotation
sys.path.insert(0,str(run/'a1-conveyor-grip'))
from geometry import pad_geometry,field_data
from grade import limits
from roll import balance
import os
k='pick_ham_sandwich_on_conveyor';v=os.environ.get('SLICE_VARIANT','slice_distal')
src=folder/'locked'/k;z=dict(np.load(src/'worker.npz'));local=z['local'].copy();world=z['world_transform'];grid=np.arange(len(local));objs=run/'a1-hoi-quality'/k/'objects'
recipe=read(run/'a1-conveyor-grip/final'/k/'config.json'); geo=Geometry(run,dict(specs[k]['input'],key=k))
def rnd(x):return round(float(x),3)
def distdata(ev):
    T,sd=field_data(objs/ev['object']/'field.npz');S,ss=field_data(objs/ev['support']/'field.npz')
    return T,sd,S,ss
def metrics(x,s,b):
    out={};g=fk(x,prior['parents'],world)
    for n in ('Clavicle','Upperarm','Forearm','Hand'):
        j=names.index(s+'_'+n);q=x[:,j,:3,:3];rv=R.from_matrix(q[:-1].transpose(0,2,1)@q[1:]).as_rotvec()*180/np.pi
        out[n]={}
        for title,start,end in [('contact',b-10,b+16),('lift',b,b+55)]:
            a=rv[start:end];p=g[start:end+1,j,:3,3]*1000
            out[n][title]=dict(step_deg=rnd(np.linalg.norm(a,axis=1).max()),accel_deg_f2=rnd(np.linalg.norm(np.diff(a,axis=0),axis=1).max()),accel_mm_f2=rnd(np.linalg.norm(np.diff(p,n=2,axis=0),axis=1).max()))
    return out
def rank(ev,window):
    s=ev['side'];obj=ev['object'];b=ev['start'];T,sd,S,ss=distdata(ev);C=np.load(here/os.getenv('SLICE_BANK','')/obj/'candidates.npz');idx=C['ids'].ravel();wr=names.index(s+'_Hand');sk=skins[s];_,pads,_=pad_geometry(prior,sk,run/'a1-slender-grip'/('skin-'+s+'.npz'),s)
    raw=local.copy();original=fk(raw,prior['parents'],world);W=original[:,wr]; donor=b+12;P=sk.points(original[donor])
    for j,ids in enumerate(pads):
        tip=P[sk.tip[j]].mean(0);jo=original[donor,C['ids'][j,-1],:3,3]*1000;u=unit(tip-jo);ds=P[ids]@u;pads[j]=ids[ds>=np.percentile(ds,42)]
    smoothweight=ease((grid-b+80)/28);w=ease((grid-b+62)/55);closed=ease((grid-b+34)/32)
    for j in [names.index(s+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')]:
        raw[:,j,:3,:3]=mix(raw[:,j,:3,:3],average_rotation(raw[:,j,:3,:3],7),smoothweight)
    g0=fk(raw,prior['parents'],world);outer=np.array(ev['outward_local']);chk=np.unique(np.r_[b,b+3,np.linspace(b,len(grid)-1,13).astype(int)]);target=target_for(geo,window,z)
    def build(c):
        x=raw.copy();rel=np.eye(4);rel[:3,:3]=C['wrist_R'][c];rel[:3,3]=C['wrist_mm'][c]*.001
        dest=T@rel;dest[:,:3,3]+=(T[:,:3,:3]@outer)*(.046*(1-closed))[:,None]
        dest[:,2,3]+=.11*(1-closed)
        des=W.copy();des[:,:3,3]+=(dest[:,:3,3]-W[:,:3,3])*w[:,None];des[:,:3,:3]=mix(W[:,:3,:3],dest[:,:3,:3],w)
        realize(x,g0,s,des);fingers(x,idx,C['finger_R'][c].reshape(-1,3,3),closed)
        x=balance(x,fk(x,prior['parents'],world),prior,names,s,b)
        return x,des
    def inspect(x,des,c,frames):
        gs=fk(x,prior['parents'],world);axis=C['signs'][c];vals=[];patches=[]
        for f in frames:
            p=sk.points(gs[f]);a=(p-T[f,:3,3]*1000)@T[f,:3,:3];d=sd(a);sp=ss((p-S[f,:3,3]*1000)@S[f,:3,:3]);pp=[]
            for j,ids in enumerate(pads):
                near=ids[abs(d[ids])<=3.5];q=a[near];normal=(sd(q+.7*axis)-sd(q-.7*axis))/1.4 if len(q) else np.array([])
                q=q[normal*(1 if j==0 else -1)>.35];pp.append(len(q)>=3 and np.ptp(q,axis=0).max()>1.5)
            reach=np.linalg.norm(des[f,:3,3]-gs[f,wr,:3,3])*1e3
            vals.append([reach,max(0,-d.min()),max(0,-sp.min()),len(crossings(p,sk,gs[f],s)),contact(p,sk,*target(f),'opposition')[0]])
            patches.append(pp)
        return np.array(vals),np.array(patches)
    rows=[]
    for c in range(len(C['score'])):
        x,des=build(c);a,p=inspect(x,des,c,chk)
        angle=np.degrees(R.from_matrix((prior['rest'][idx,:3,:3].transpose(0,2,1)@x[b,idx,:3,:3])).magnitude());over=max(0,max(angle[j]-limits(names[n])[0] for j,n in enumerate(idx)))
        armids=[names.index(s+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')]
        angles=np.degrees(R.from_matrix((prior['rest'][armids,:3,:3].transpose(0,2,1)@x[:,armids,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(len(x),4)
        armex=np.maximum(angles-np.array([limits(names[n])[0] for n in armids]),0).max()
        gg=fk(x[b-60:b],prior['parents'],world)
        pre_cross=sum(bool(crossings(sk.points(q),sk,q,s)) for q in gg)
        speed=metrics(x,s,b)['Hand']['contact']['step_deg']
        factors=dict(pre_cross=pre_cross,armex=rnd(armex),speed=speed,thumb=int(p[:,0].sum()),digits=p.sum(0).astype(int).tolist(),worst_reach=rnd(a[:,0].max()),penetration_mm=rnd(a[:,1].max()),support_pen_mm=rnd(a[:,2].max()),cross=int(a[:,3].sum()),miss=int((a[:,4]==0).sum()),over_deg=rnd(over))
        cost=7000*pre_cross+900*armex+6*speed+5000*factors['cross']+1000*(~p[:,0]).mean()+500*factors['miss']+200*np.maximum(0,2-p[:,1:].sum(1)).mean()+12*max(0,a[:,1].max()-2)**2+4*max(0,a[:,2].max()-3)**2+30*over+3*a[:,0].max()-15*p[:,1:].sum(1).mean()+.1*C['score'][c]
        rows.append((float(cost),c,factors))
    rows.sort();print(obj,rows[:4],flush=True)
    c=rows[0][1];x,des=build(c);a,p=inspect(x,des,c,range(b,len(x)))
    return x,dict(object=obj,side=s,contact_frame=b,source_onset=window.get('motion_onset',window.get('source_onset')),chosen=c,rank=rows[:6],object_relative_wrist_rotation=C['wrist_R'][c].tolist(),object_relative_wrist_mm=C['wrist_mm'][c].tolist(),finger_local_rotations=C['finger_R'][c].tolist(),digit_bones=[names[i] for i in idx],distal_targets_mm=C['goals'][c].tolist(),thumb_face_normal=C['signs'][c].tolist(),hold_frames=len(p),distal_contact_counts=p.sum(0).tolist(),opposed_2=int((p[:,0]&(p[:,1:].sum(1)>=2)).sum()),opposed_4=int(p.all(1).sum()),max_depth_mm=rnd(a[:,1].max()),max_support_depth_mm=rnd(a[:,2].max()),before=metrics(local,s,b),after=metrics(x,s,b))
if __name__=='__main__':
    events=[]
    for ev in recipe['events']:
        if ev['side']=='R' and os.environ.get('SLICE_KEEP_RIGHT'):
            right=folder/os.environ['SLICE_KEEP_RIGHT']/k;old=np.load(right/'worker.npz')['local'];ids=[i for i,n in enumerate(names) if n.startswith('R_')];local[:,ids]=old[:,ids]
            record=next(e for e in read(right/'config.json')['slice_pinch']['events'] if e['side']=='R')
            events.append(dict(record,inherited_right_worker=sha(right/'worker.npz')));continue
        win=next(e for e in specs[k]['windows'] if e['side'][0].upper()==ev['side'])
        local,r=rank(ev,win);events.append(r)
    out=folder/v/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=local))
    cfg=read(src/'config.json');cfg.update(parent_variant='locked',parent_worker_sha256=sha(src/'worker.npz'),worker_sha256=sha(out/'worker.npz'),slice_pinch=dict(events=events,fit_sha256=sha(here/'fit.py'),replay_sha256=sha(__file__),approach_frames=62,closure_frames=32,arm_smoothing_sigma=7))
    (out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False))
