"""Search both equivalent sides of the lever cap, plant the hand after the approach and solve the whole arm."""
from registered_stove_grip import bind
from knob_skin import *
from knob_phase import simulator
from lock import realize,ease
from grade import limits
from girdle_trajectory import project
from render_queue import render
V='overnight_matched_knob_reach'
def fit(k):
    tri,T,scene=bind(k);e,truth,axis,c,rad,fiterr,M,field=model=rig(k);parent='overnight_matched_stove';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];world=z['world_transform'];g=fk(x,prior['parents'],world);s=e['side'][0].upper();sk=skins[s];w=names.index(s+'_Hand');W=g[:,w];ww=M@W;inv=np.linalg.inv(M);a,b=e['start'],e['end_exclusive'];n=len(x);fr=np.arange(n);ramp=ease((fr-a+38)/35)*ease((b+25-fr)/26)
    baseline=(W[a,:3,3]-inv[a,:3,:3]@c-inv[a,:3,3])@M[a,:3,:3].T;baseline=unit(baseline-axis*(baseline@axis))
    points,area,sl=pad_points(k,z,g,M,40);sim=simulator(model,area,sl);move=abs(np.diff(truth))>np.deg2rad(.12)
    early=ease((fr-(a-60))/18);samples=np.unique(np.r_[np.linspace(a,b-1,19).astype(int),max(0,a-3)]);tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));opts=[]
    for angle in [0,180,-180,150,-150,-28,28]:
        for height in [0.,.030,.065,.10]:
            for advance in (2,6,12,20):
                dist=early*(1-ease((fr-a+advance)/advance));rot=R.from_rotvec((np.deg2rad(angle)*ramp)[:,None]*axis).as_matrix()
                dr=(inv[:,2,:3]+.60*baseline)*dist[:,None]*height;P=(points-c)@rot.transpose(0,2,1)+c+dr[:,None];act,hit,force=sim(P);err=np.rad2deg(act-truth);pre=float(abs(err[:a+1]).max());cov=float(hit[move].mean());final=float(abs(err[-1]));rms=float(np.mean(err**2)**.5)
                goal=ww.copy();goal[:,:3,:3]=rot@ww[:,:3,:3];goal[:,:3,3]=(rot@(ww[:,:3,3]-c)[:,:,None])[:,:,0]+c+dr
                Y=x.copy();realize(Y,g,s,inv@goal);jj=[names.index(s+'_'+j) for j in ('Forearm','Hand','Upperarm')]
                ang=np.rad2deg(R.from_matrix((prior['rest'][jj,:3,:3].transpose(0,2,1)@Y[:,jj,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(n,-1);ex=max(0,(ang-[limits(names[i])[0] for i in jj]).max())
                cfg=dict(cap_rotation_deg=angle,clearance_height_m=height,arrival_span=advance,probe=dict(pre=pre,coverage=cov,error=final,rmse=rms,max_excess=ex))
                score=3*pre+1.1*rms+1.3*final+90*(1-cov)+4*max(0,pre-2.5)+.15*ex
                opts.append((score,abs(angle),Y,cfg))
    best=None;chosen=[]
    for angle in (0,28,150,180):chosen.extend(sorted([i for i in opts if i[1]==angle],key=lambda i:i[0])[:3])
    geo=Geometry(run,dict(specs[k]['input'],key=k));target=target_for(geo,e,z)
    for score,absangle,seed,cfg in sorted(chosen,key=lambda i:i[0]):
        G=fk(seed,prior['parents'],world);pts,area,sl=pad_points(k,z,G,M,40);act,hit,force=simulator(model,area,sl)(pts);err=np.rad2deg(act-truth);pre=float(abs(err[:a+1]).max());rms=float(np.mean(err**2)**.5);cov=float(hit[move].mean());final=float(abs(err[-1]));op=0;deep=0.;d0=0
        for t in samples:
            P=sk.points(G[t]);sc,B=target(t);pp=P*.001@B[:3,:3].T+B[:3,3];depth=-1000*sc.compute_signed_distance(tensor(pp),nthreads=1,nsamples=3).numpy().min();deep=max(deep,depth);op+=int(t>=a and not contact(P,sk,sc,B,'opposition')[0])
        y=seed.copy();arm=project(y,G,world,s,natural=True,polish=True,steps=245);joints=[names.index(s+'_'+j) for j in ('Upperarm','Forearm','Hand','Clavicle')];ang=np.rad2deg(R.from_matrix((prior['rest'][joints,:3,:3].transpose(0,2,1)@y[:,joints,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(n,-1);ex=float(max(0,(ang-[limits(names[i])[0] for i in joints]).max()))
        active_miss=arm['max_wrist_error_mm'];risk=int(op>0)+int(deep>4)+int(ex>.12)+int(arm['minimum_forearm_clearance_mm']<-22)+int(active_miss>.4)+int(pre>=3 or rms>=8 or cov<=.9 or final>=8)
        rank=(risk,int(op>0),op+3*max(0,deep-3)+.7*ex+8*active_miss+2*pre+rms+40*(1-cov)+final)
        if best is None or rank<best[0]:best=rank,y,dict(**cfg,measured=dict(opposition_misses=op,peak_depth_mm=float(deep),arm_excess=ex,pre=pre,rmse=rms,coverage=cov,error=final),arm=arm)
        if risk==0:break
    rank,y,cfg=best;out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y));(out/'config.json').write_text(json.dumps(dict(scene_override=scene,parent=parent,parent_sha=sha(src),solver_sha=sha(__file__),worker_sha256=sha(out/'worker.npz'),recipe=cfg)))
    evaluate(k,V);assess((V,k));rec=measure(k,V,model);print(k,rank,cfg['measured'],summarize(k,V)['geometry_reasons'],rec['trials']['1000-0.65-hand1'],flush=True);render(k,V)
