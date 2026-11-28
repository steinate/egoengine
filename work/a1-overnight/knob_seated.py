"""Shape an unloaded path clear of the dial, then seat the previously qualified anatomical grasp."""
from knob_phase import *
V='overnight_knob_seated'
def fit(k):
    base='overnight_knob_wrench';src=worker_path(k,base);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);model=rig(k);e,truth,axis,c,radius,_,M,field=model
    a,b=e['start'],e['end_exclusive'];s=e['side'][0].upper();sk=skins[s];w=names.index(s+'_Hand');W=G[:,w];ww=M@W;inv=np.linalg.inv(M);t=np.arange(len(G));points,area,sl=pad_points(k,z,G,M,1000);sim=simulator(model,area,sl)
    center=ww[a,:3,3];out=unit(center-c-axis*((center-c)@axis));side=np.cross(axis,out);up=axis*np.sign((center-c)@axis);target=target_for(Geometry(run,dict(specs[k]['input'],key=k)),e,z)
    anchor=np.unique(np.r_[a,np.linspace(a,b-1,12,dtype=int),b-1]);sampled=[(i,*target(i)) for i in anchor];budget=len(G)
    def positions(v):
        h,dx,dy,angle,reach,finish,late,loaded,radial,tang,vertical=v
        entry=ease((t+1)/18)*(1-ease((t-a+reach)/reach));ramp=ease((t-a+reach+14)/14)*(1-ease((t-a+finish+2)/(finish+2)))
        eng=ease((t-a+8)/8)*ease((b+18-t)/18);turn=np.clip((truth-truth[a])/abs(truth[b-1]-truth[a]),-1,1)
        offset=entry[:,None]*(up*h+out*dx+side*dy)+eng[:,None]*(out*radial+side*tang+up*vertical)
        Q=R.from_rotvec(axis*(ramp*angle+eng*(late+loaded*turn))[:,None]).as_matrix()
        return offset,Q
    def advance(p,n,mu=.65):
        off,Q=positions(p);pts=(points[:n]-c)@Q[:n].transpose(0,2,1)+c+off[:n,None]
        return sim(pts,mu)
    def score(h,hit):
        n=len(h);diff=np.rad2deg(h-truth[:n]);pr=max(abs(diff[:a+1]));term=abs(diff[-1]);rmse=np.mean(diff*diff)**.5;mov=abs(np.diff(truth[:n]))>np.deg2rad(.12);coverage=hit[mov].mean() if mov.any() else 1
        return 1.2*pr+10*max(0,pr-2.4)+.8*rmse+.8*term+4*max(0,term-6)+60*max(0,.95-coverage)
    def realize_pose(v):
        offset,Q=positions(v);goal=ww.copy();goal[:,:3,3]=(Q@(ww[:,:3,3]-c)[:,:,None])[:,:,0]+c+offset;goal[:,:3,:3]=Q@ww[:,:3,:3];y=x.copy();realize(y,G,s,inv@goal);return y
    def admissible(v):
        y=realize_pose(v);gg=fk(y[anchor],prior['parents'],z['world_transform'])
        for gi,(i,sc,M0) in zip(gg,sampled):
            P=sk.points(gi);opp,_,_=contact(P,sk,sc,M0,'opposition')
            if not opp:return False
            if sc.compute_signed_distance(tensor(P*.001@M0[:3,:3].T+M0[:3,3]),nthreads=1,nsamples=3).numpy().min()<-.00345:return False
        return True
    stored=[];rng=np.random.default_rng(619);parent=np.r_[.065,.04,0,0,21,6,0,0,0,0,0];scale=np.array([.13,.11,.10,1.,22,8,.06,.15,.0018,.0018,.0014]);lo=np.array([.015,-.09,-.1,-.95,9,1,-.07,-.16,-.002,-.002,-.002]);hi=np.array([.18,.15,.10,.95,46,15,.07,.16,.002,.002,.002]);pool=[parent];screenlog=[]
    seen=set()
    for epoch in range(4):
        draws=qmc.Sobol(11,scramble=True,seed=153+epoch).random_base2(8)*2-1
        pars=[np.clip(pool[i%len(pool)]+row*scale*(1 if epoch==0 else .65 if epoch==1 else .35),lo,hi) for i,row in enumerate(draws)]
        if epoch==0:pars[:128]=[np.r_[p[:6],0.,0.,0.,0.,0.] for p in pars[:128]]
        costs=[]
        for par in pars:
            h,hit,_=advance(par,a+1);costs.append((score(h,hit),rng.uniform(),par))
        eligible=0
        for _,__,par in sorted(costs,key=lambda item:item[:2]):
            if not admissible(par):continue
            h,hit,_=advance(par,budget);rough=score(h,hit);stored.append((rough,par));eligible+=1
            if eligible>=44:break
        pool=[p for v,p in sorted(stored,key=lambda item:item[0])[:7]] or [parent]
        screenlog.append([epoch,eligible,min([v for v,p in stored],default=None)]);print(k,screenlog[-1],flush=True)
    best=None
    for _,par in sorted(stored,key=lambda item:item[0])[:44]:
        y=realize_pose(par);gg=fk(y,prior['parents'],z['world_transform']);pts,areas,slices=pad_points(k,z,gg,M,1000);real=simulator(model,areas,slices)
        value=max(score(*real(pts,mu)[:2]) for mu in (.45,.65))
        if best is None or value<best[0]:best=value,y,par
    if best is None:return
    val,y,par=best;dest=folder/V/k;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=y))
    (dest/'config.json').write_text(json.dumps(dict(parent=base,parent_sha256=sha(src),worker_sha256=sha(dest/'worker.npz'),solver_sha256=sha(__file__),screen=screenlog,parameters=par.tolist(),final_rollout_score=val)))
    evaluate(k,V);assess((V,k));print(k,summarize(k,V)['geometry_reasons'],measure(k,V,model)['trials'],flush=True)
def safe(k):
    try:fit(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex:list(ex.map(safe,['rotate_the_right_hearth_right_arm_clockwise','rotate_the_right_hearth_left_arm_counterclockwise']))
