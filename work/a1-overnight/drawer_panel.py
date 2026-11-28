"""Press a broad exposed portion of the moving drawer panel with multiple uncrossed native finger pads."""
from drawer_asset_fit import bind,K,PV
from drawer_free import *
import appliance
from drawer_exterior import front_depth
from lock import R,realize,ease,fingers
from grade import limits
from scipy.stats import qmc
from scipy.ndimage import gaussian_filter1d,distance_transform_edt
from collections import Counter
V='overnight_matched_panel'
def basis(n,alt):
    n=unit(n);l=unit(alt-n*(alt@n));return np.stack((n,l,np.cross(n,l)),axis=1)
def solve(k, stance=None):
    if plan[k]['variant']=='registered_drawer':return
    override=bind() if k==K else {};srcv=PV if k==K else 'overnight_free_reach' if worker_path(k,'overnight_free_reach').is_file() else plan[k]['variant']
    src=worker_path(k,srcv)
    if not src.is_file():return
    e,Q,field,truth,du=rig(k);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);s=e['side'][0].upper();sk=skins[s];n=len(x);t=np.arange(n);a=e['start'];b=e['end_exclusive'];mid=(a+b)//2
    shift=np.zeros(3)
    if stance is not None:
        # Constant world translation of an upright body. Both cameras and every scene prim stay fixed.
        shift=Q@np.asarray(stance);root=int(np.flatnonzero(prior['parents']<0)[0]);wt=z['world_transform'];x=x.copy()
        if wt.ndim==2:x[:,root,:3,3]+=np.linalg.solve(wt[:3,:3],shift)
        else:x[:,root,:3,3]+=np.linalg.solve(wt[:,:3,:3],np.broadcast_to(shift,(n,3))[...,None])[...,0]
        G=fk(x,prior['parents'],wt)
    wr=names.index(s+'_Hand');W=G[:,wr];js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)];arm=[names.index(s+'_'+j) for j in ['Upperarm','Forearm','Hand']];tar=target_for(Geometry(run,dict(specs[k]['input'],key=k)),e,z);sc,M=tar(mid);tree,stat=appliance.shell(k);base=field.values;bin0=Counter(np.round(base[np.isfinite(base)]/.003)).most_common(1)[0][0]*.003;plane=np.isfinite(base)&(abs(base-bin0)<.004);rad=distance_transform_edt(plane,sampling=[np.diff(g).mean() for g in field.grid]);ids=np.argwhere(rad>.008)
    if len(ids)==0:return
    rr=np.random.default_rng(906);locs=ids[rr.choice(len(ids),min(70,len(ids)),replace=False)];anchors=np.c_[field.grid[0][locs[:,0]],field.grid[1][locs[:,1]],base[locs[:,0],locs[:,1]]+truth[mid]]@Q.T
    dirs=qmc.Sobol(2,scramble=True,seed=815).random_base2(9);zdir=2*dirs[:,1]-1;angles=dirs[:,0]*2*np.pi;dirs=np.c_[np.sqrt(1-zdir*zdir)*np.cos(angles),np.sqrt(1-zdir*zdir)*np.sin(angles),zdir];allposes=[];counts=Counter()
    g0=G[mid];basewr=W[mid];idx=np.stack([i[np.linspace(0,len(i)-1,48,dtype=int)] for i in sk.tip]);top=Q[:,1];push=Q[:,2];sid=Q[:,0];r=qmc.Sobol(5,scramble=True,seed=287).random_base2(6)*2-1
    for it,fingerspace in enumerate(r):
        y=x[mid:mid+1].copy();fingers(y,js,prior['rest'][js,:3,:3],np.array([(it%5)/4]));flex=np.zeros((15,3));flex[:,2]=np.repeat(fingerspace*.34,3)*np.tile([.5,.8,.7],5);y[0,js,:3,:3]=y[0,js,:3,:3]@R.from_rotvec(flex).as_matrix();g=fk(y,prior['parents'],z['world_transform'])[0];P=sk.points(g)*.001
        if crossings(P*1000,sk,g,s):continue
        counts['valid fingers']+=1
        p=(P-basewr[:3,3])@basewr[:3,:3];proj=p@dirs.T;peak=proj.max(0);tip=np.stack([np.partition(proj[ids0],-3,axis=0)[-3] for ids0 in idx]);gap=np.sort(peak-tip,axis=0)
        order=np.argsort(6*gap[1]+2*gap[2]+.4*gap[3]);chosen=[]
        for j in order:
            if gap[1,j]>.0028:break
            if any(dirs[j]@dirs[i]>.96 for i in chosen):continue
            counts['two near plane']+=1;chosen.append(j);direction=dirs[j];front=p[peak[j]-proj[:,j]<.0014].mean(0);alt=np.eye(3)[np.argmin(abs(direction))]
            for roll in np.linspace(0,2*np.pi,12,endpoint=False):
                orn=basis(push,np.cos(roll)*top+np.sin(roll)*sid)@basis(direction,alt).T
                rotcost=R.from_matrix(orn.T@basewr[:3,:3]).magnitude()
                if rotcost>2.74:continue
                counts['rotation']+=1
                u=p@orn.T;reach=anchors-orn@front
                for i in rr.choice(len(anchors),min(16,len(anchors)),replace=False):
                    world=u+reach[i];ab=world@Q;surface=field(ab[:,:2]);penetration=np.where(np.isfinite(surface),ab[:,2]-surface-truth[mid],-1.)
                    # A ray missing the moving front cannot be counted as a nearly touching finger.
                    valid=np.isfinite(surface)
                    if not valid.any() or (valid[idx].sum(1)>=3).sum()<2:continue
                    counts['visible']+=1
                    if not -.012<penetration.max()<.007:continue
                    counts['gap']+=1
                    corr=-.0001-penetration.max();ab[:,2]+=corr;world+=corr*push;origin=reach[i]+corr*push;gaps=np.sort(np.where(valid[idx],abs(penetration[idx]+corr),np.inf),axis=1)[:,2];rank=np.sort(gaps)
                    if rank[1]>.00235:continue
                    counts['opposed']+=1
                    cost=2500*rank[1]+1300*min(rank[2],.012)+22*np.linalg.norm(origin-basewr[:3,3])+1.7*rotcost
                    if len(allposes)>=45 and cost>allposes[-1][0]:continue
                    full=-front_depth(sc,world,M,push,tensor);static=-front_depth(tree,world,stat[mid],push,tensor)
                    if min(full)<-.002:continue
                    counts['target exterior']+=1
                    if min(static)<-.0025:continue
                    counts['static exterior']+=1
                    anchor=np.eye(4);anchor[:3,:3]=orn;anchor[:3,3]=origin
                    allposes.append((cost,anchor,y[0,js,:3,:3].copy(),dict(patch=anchors[i].tolist(),roll=roll,opening=(it%5)/4,digit_shape_rad=flex[:,2].tolist(),pad_normal=direction.tolist(),projected_gaps_mm=(1000*gaps).tolist())))
                    if len(allposes)>=56:allposes.sort(key=lambda v:v[0]);allposes=allposes[:45]
            if len(chosen)>=3:break
    print(k,counts,flush=True)
    if not allposes:print(k,'no valid planar patch',flush=True);return
    mats=np.tile(np.eye(4),(n,1,1));mats[:,:3,3]=(truth-truth[mid])[:,None]*push;mix=ease((t-a+26)/26)*ease((b+19-t)/20);TS=np.unique(np.r_[max(0,a-6),a,np.linspace(a,b-1,9,dtype=int),min(n-1,b+5)]);fullset=[];m0=appliance.mesh_model(s,'forearm')[::3]
    for score,anc,frot,par in sorted(allposes,key=lambda j:j[0])[:90]:
        ref=mats@anc;diff=np.linalg.solve(W,ref);diff[:a]=diff[a];diff[b:]=diff[b-1]
        goal=W.copy();goal[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(diff[:,:3,:3]).as_rotvec()*mix[:,None]).as_matrix();goal[:,:3,3]+=(W[:,:3,:3]@(diff[:,:3,3]*mix[:,None])[:,:,None])[:,:,0];y=x.copy();realize(y,G,s,goal);fingers(y,js,frot,mix);gg=fk(y[TS],prior['parents'],z['world_transform']);pen=intr=0.;ng=0
        for g,f in zip(gg,TS):
            skp=sk.points(g)*.001;fore=m0@g[:,:3,:].transpose(0,2,1).reshape(-1,3);P=np.concatenate([fore,skp]);ss=-front_depth(tree,P,stat[f],push,tensor);intr=max(intr,-ss.min()*1000);T,iv=tar(f);ds=-front_depth(T,skp,iv,push,tensor);pen=max(pen,-ds.min()*1000)
            if a<=f<b:
                points=skp[idx]@Q;gaps=1000*abs(points[...,2]-field(points[...,:2])-truth[f]);gaps=np.sort(np.nan_to_num(gaps,nan=100.),axis=1)[:,2]
                if (gaps<3).sum()<2:ng+=1
        angles=R.from_matrix((prior['rest'][arm,:3,:3].transpose(0,2,1)@y[TS][:,arm,:3,:3]).reshape(-1,3,3)).magnitude().reshape(len(TS),3)*180/np.pi;exc=np.maximum(0,angles-[limits(names[i])[0] for i in arm]).max()
        fullset.append((7*ng+15*max(0,intr-2.5)+10*max(0,pen-2)+3*exc+score*.3,goal,frot,par))
    best=None
    for base,goal,frot,par in sorted(fullset,key=lambda j:j[0])[:16]:
        y=x.copy();realize(y,G,s,goal);fingers(y,js,frot,mix);gg=fk(y,prior['parents'],z['world_transform']);points=np.stack([sk.points(g)[idx]*.001@Q for g in gg]);dep=points[...,2]-field(points[...,:2])-truth[:,None,None];dep=np.nan_to_num(dep,nan=-10);spd=np.gradient(truth,1./30);demand=np.clip(.9+5.5*spd+.6*np.gradient(spd,1./30),.03,7)
        for factor in (.8,1.,1.4):
            lo=-dep.max(axis=(1,2))-.006;hi=lo+.013
            for _ in range(15):
                mid0=(lo+hi)/2;dd=dep+mid0[:,None,None];force=np.minimum(3.,285*np.maximum(0,dd+.0012).sum(2)).sum(1);small=force<factor*demand;lo=np.where(small,mid0,lo);hi=np.where(small,hi,mid0)
            advance=np.clip((lo+hi)*.5,-.022,.022);advance[:a]=np.minimum(advance[:a],-dep[:a].max(axis=(1,2))-.002);advance=gaussian_filter1d(advance*mix,.9)
            dest=goal.copy();dest[:,:3,3]+=advance[:,None]*push;yp=x.copy();realize(yp,G,s,dest);fingers(yp,js,frot,mix);actual=fk(yp,prior['parents'],z['world_transform']);pp=np.stack([sk.points(g)[idx]*.001@Q for g in actual]);rec=pressure(pp,field,truth,a,b,.9,True);se=pressure(pp,field,truth,a,b,.5,True);value=base+35*(not rec['passed'])+12*(not se['passed'])+80*(1-rec['frames_two_front_pads']/(b-a))+1.5*rec['rmse_mm']+rec['precontact_excursion_mm']+abs(rec['final_mm']-rec['reference_mm'])*.8
            if best is None or value<best[0]:best=(value,yp,dict(parameters=par,desired_mid=dest[mid].tolist(),achieved_mid=actual[mid,wr].tolist(),digit_rot=frot.tolist(),shoulder_mid=actual[mid,arm[0],:3,3].tolist(),gain=factor,normal_motion_m=advance.tolist(),pressure=rec,sensitivity=se))
    val,y,cfg=best;variant=V if stance is None else 'overnight_drawer_stance_'+''.join(('m' if c<0 else 'p')+str(round(abs(c)*100)) for c in stance);out=folder/variant/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y));cfg.update(key=k,parent=srcv,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),scene_override=override,front_mode_m=bin0,stance_axes_m=stance,root_offset_m=shift.tolist());(out/'config.json').write_text(json.dumps(cfg));evaluate(k,variant);assess((variant,k));appliance.audit(k,variant);measure(k,variant);q=summarize(k,variant);print(k,round(val,2),q['geometry_reasons'],cfg['pressure'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:list(ex.map(safe,[k for k in plan if k.startswith('push_the_storagefurniture')]))
