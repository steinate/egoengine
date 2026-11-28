"""Let the fingers unload before the measured drawer rolls back; preserve its recorded motion and camera."""
from slider_seating import *
from render_queue import render
def fit(k='push_the_storagefurniture_right_arm_middle'):
    v='overnight_drawer_unload';e,Q,field,ref,_=rig(k);a,b=e['start'],e['end_exclusive'];s=e['side'][0].upper();sk=skins[s];wr=names.index(s+'_Hand');fs=np.arange(len(ref));n=len(fs);mu=.9;move=abs(np.diff(ref))>.00015;ids=np.stack([p[np.linspace(0,len(p)-1,48,dtype=int)] for p in sk.tip]);pool=[];N=1024
    def score(base,shift,mu):
        h=np.zeros(n);hit=np.zeros(n-1);fn(base,np.ascontiguousarray(shift),n,5,48,mu,h,hit)
        err=(h-ref)*1000;pre=max(abs(err[:a+1]));rmse=np.sqrt(np.mean(err**2));gap=base+(shift-ref)[:,None,None];count=(((gap>-.003)&(gap<.0025)).sum(2)>=3).sum(1);coverage=hit[move].mean();many=(count[a:b]>=2).mean();end=abs(err[-1])
        rank=(int(pre>=3.9)+int(end>=9.8)+int(coverage<.88)+int(many<.85)+int(rmse>=8),4*max(0,pre-3)+2*max(0,end-8)+80*max(0,.89-coverage)+95*max(0,.9-many)+.55*rmse+.2*end+pre)
        return rank,[pre,rmse,coverage,many,end]
    for parent in ('overnight_end_stop','overnight_beam_push','overnight_surface_servo'):
        src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr];P=np.stack([sk.points(gg)[ids]*.001@Q for gg in g]);base=np.ascontiguousarray(P[...,2]-field(P[...,:2]));options=[]
        params=qmc.Sobol(7,scramble=True,seed=917).random_base2(10)
        for row in params:
            early,l1,l2,d1,d2,d3,push=row
            u=-.021*early*ease((fs-a+34)/17)*(1-ease((fs-a+4)/14))
            # Unload the last few mm as the reference approaches its furthest extension; keep unloading after release.
            t1=b-26+18*l1;t2=b-9+9*l2
            u+=.002*(2*push-1)*ease((fs-a+7)/15)*(1-ease((fs-t1)/12))
            u-=.009*d1*ease((fs-t1)/12)+.017*d2*ease((fs-t2)/9)+.043*d3*ease((fs-b+2)/7)
            rank,stat=score(base,u,.9);options.append((rank,u,stat))
        for rank,u,stat in sorted(options,key=lambda c:c[0])[:12]:
            y=x.copy();W1=W.copy();W1[:,:3,3]+=u[:,None]*Q[:,2];realize(y,g,s,W1);gg=fk(y,prior['parents'],z['world_transform']);PP=np.stack([sk.points(gg0)[ids]*.001@Q for gg0 in gg]);bs=np.ascontiguousarray(PP[...,2]-field(PP[...,:2]));r1,t1=score(bs,fs*0.,.9);r2,t2=score(bs,fs*0.,.5);pool.append(((r1[0],r2[0],r1[1]+.16*r2[1]),z,y,u,parent,t1,t2))
        print(k,parent,sorted(options,key=lambda c:c[0])[0][2],flush=True)
    _,z,y,u,parent,t1,t2=min(pool,key=lambda c:c[0]);d=folder/v/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=y));(d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(worker_path(k,parent)),solver_sha256=sha(__file__),worker_sha256=sha(d/'worker.npz'),unload_m=u.tolist(),nominal=t1,weaker_brake=t2)))
    evaluate(k,v);assess((v,k));appliance.audit(k,v);measure(k,v);q=summarize(k,v);print(q['geometry_reasons'],t1,t2,flush=True)
    if not q['geometry_reasons'] and read(HERE/'drawer_free'/v/(k+'.json'))['trials']['0.9-1']['passed']:render(k,v)
