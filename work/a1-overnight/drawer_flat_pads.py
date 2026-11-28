"""Align several independent distal pads on a planar furniture front and preserve braked passive travel."""
from drawer_asset_fit import bind,K,PV
from drawer_free import *
from lock import realize,ease,fingers
from scipy.spatial.transform import Rotation as R
from scipy.stats import qmc
from scipy.ndimage import gaussian_filter1d
from appliance import audit
V='overnight_matched_flatpads'
def fit():
    override=bind();k=K;src=worker_path(k,PV);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);e,Q,field,truth,_=rig(k)
    a,b=e['start'],e['end_exclusive'];mid=(a+b)//2;sk=skins['L'];w=names.index('L_Hand');js=[names.index('L_'+d+str(i)) for d in DIGITS for i in (1,2,3)];fr=np.arange(len(x))
    idx=[u[np.linspace(0,len(u)-1,48,dtype=int)] for u in sk.tip]
    options=[];P=G[mid,w];geom=Geometry(run,dict(specs[k]['input'],key=k));sc,M=target_for(geom,e,z)(mid)
    def instant(par):
        pitch,yaw,dx,dy,*u=par
        joints=x[mid,js,:3,:3].copy();r=np.zeros((15,3));r[:,2]=np.repeat(u,3)*np.tile([.6,.9,.65],5)
        joints=joints@R.from_rotvec(r).as_matrix();xp=x[mid:mid+1].copy();xp[0,js,:3,:3]=joints
        gg=fk(xp,prior['parents'],z['world_transform'])[0];skin=sk.points(gg)*.001
        if crossings(skin*1000,sk,gg,'L'):return
        tilt=R.from_rotvec(pitch*Q[:,0]+yaw*Q[:,1]).as_matrix();points=(skin-P[:3,3])@tilt.T+P[:3,3]+dx*Q[:,0]+dy*Q[:,1];pq=points@Q;height=field(pq[:,:2]);valid=np.isfinite(height)
        if not np.any(valid):return
        depth=np.where(valid,pq[:,2]-height-truth[mid],-2)
        # Place the most protruding surface just outside the outer panel and check the full triangle surface.
        shift=-depth.max()-.00005
        if abs(shift)>.055:return
        points+=shift*Q[:,2];projected=points@M[:3,:3].T+M[:3,3]
        sd=sc.compute_signed_distance(tensor(projected),nthreads=1,nsamples=3).numpy()
        if sd.min()<-.0015:return
        gaps=sd[idx]*1000;rep=np.sort(abs(gaps-.7),axis=1)[:,3];eligible=(rep<2.6).sum()
        if eligible<2:return
        frame=P.copy();frame[:3,:3]=tilt@P[:3,:3];frame[:3,3]+=dx*Q[:,0]+dy*Q[:,1]+shift*Q[:,2]
        value=4*np.sort(rep)[1]+2*np.sort(rep)[2]+9*max(0,.0001-sd.min())+.65*(pitch*pitch+yaw*yaw)+2*abs(dx)+2*abs(dy)
        return value,frame,joints,par
    draws=qmc.Sobol(9,scramble=True,seed=208).random_base2(11)*2-1;scale=[.55,.55,.085,.049,.16,.38,.38,.38,.3]
    for par in np.vstack([np.zeros(9),draws*scale]):
        ans=instant(par)
        if ans is not None:options.append(ans)
    print('eligible multiple-pad poses',len(options),flush=True)
    assert options
    mix=ease((fr-a+24)/24)*ease((b+17-fr)/18);W=G[:,w];best=None
    for _,frame,joints,par in sorted(options,key=lambda v:v[0])[:60]:
        desired=np.repeat(frame[None],len(x),axis=0);desired[:,:3,3]+=(truth-truth[mid])[:,None]*Q[:,2]
        delta=R.from_matrix(W[:,:3,:3].transpose(0,2,1)@desired[:,:3,:3]).as_rotvec()
        dest=W.copy();dest[:,:3,3]+=(desired[:,:3,3]-W[:,:3,3])*mix[:,None];dest[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(delta*mix[:,None]).as_matrix()
        y=x.copy();realize(y,G,'L',dest);fingers(y,js,joints,mix);gg=fk(y,prior['parents'],z['world_transform'])
        pts=np.stack([sk.points(g)[idx]*.001@Q for g in gg]);base=pts[...,2]-field(pts[...,:2])-truth[:,None,None];valid=np.isfinite(base)
        base=np.nan_to_num(base,nan=-10.);srcvel=np.gradient(truth,1./30);force=np.clip(.9+5.5*srcvel+.6*np.gradient(srcvel,1./30),.1,6)
        for gain in [.85,1.1,1.45]:
            lo=-base.max(axis=(1,2))-.005;hi=lo+.010
            for j in range(14):
                center=(lo+hi)/2;comp=np.where(valid,np.maximum(0.,base+center[:,None,None]+.0012),0.);load=np.minimum(3.,285*comp.sum(2)).sum(1);small=load<force*gain
                lo=np.where(small,center,lo);hi=np.where(small,hi,center)
            adv=np.clip((lo+hi)*.5,-.04,.04);adv[:a]=np.minimum(adv[:a],-base[:a].max(axis=(1,2))-.002)
            adv*=mix;adv=gaussian_filter1d(adv,.75)
            final=dest.copy();final[:,:3,3]+=adv[:,None]*Q[:,2];yy=x.copy();realize(yy,G,'L',final);fingers(yy,js,joints,mix)
            gg=fk(yy,prior['parents'],z['world_transform']);pt=np.stack([sk.points(g)[idx]*.001@Q for g in gg]);r=pressure(pt,field,truth,a,b,.9,True)
            weak=pressure(pt,field,truth,a,b,.5,True);cost=(b-a-r['frames_two_front_pads'])*2+50*(not r['passed'])+10*(not weak['passed'])+r['rmse_mm']+abs(r['final_mm']-r['reference_mm'])+r['precontact_excursion_mm']
            if best is None or cost<best[0]:best=(cost,yy,dict(params=par.tolist(),gain=gain,normal_displacement_m=adv.tolist(),nominal=r,sensitivity=weak))
    _,xx,cfg=best;out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=xx));(out/'config.json').write_text(json.dumps(dict(parent=PV,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),scene_override=override,fit=cfg)))
    evaluate(k,V);assess((V,k));audit(k,V);measure(k,V);print(summarize(k,V)['geometry_reasons'],cfg['nominal'],cfg['sensitivity'])
if __name__=='__main__':fit()
