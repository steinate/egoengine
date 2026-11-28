"""Align the unloaded hand with the knob before lowering and closing it, avoiding pre-rotation."""
from knob_fit import *
import os
V=os.environ.get('KNOB_APPROACH_VARIANT','overnight_knob_approach')
def solve(k):
    if not specs[k]['windows'][0].get('object'):return
    model=rig(k);e,truth,axis,c,radius,_,M,field=model;a=e['start'];b=e['end_exclusive'];side=e['side'][0].upper()
    cn=HERE/'knob_trace'/(k+'.json')
    if not cn.exists():return
    record=read(cn);parent=record['variant'];src=worker_path(k,parent);assert sha(src)==record['worker']
    z=dict(np.load(src));base=z['local'];g=fk(base,prior['parents'],z['world_transform']);w=names.index(side+'_Hand');W=g[:,w];n=len(g);fr=np.arange(n)
    world=np.linalg.inv(M);aw=world[a,:3,:3]@axis;center=world[a,:3,:3]@c+world[a,:3,3]
    aw*=np.sign((W[a,:3,3]-center)@aw) or 1
    rad=unit(W[a,:3,3]-center-aw*((W[a,:3,3]-center)@aw));tangent=np.cross(aw,rad);js=[names.index(side+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
    sk=skins[side];rest=prior['rest'][js,:3,:3];move=abs(np.diff(truth))>np.deg2rad(.12)
    def candidate(par):
        length,alt,lat,spin,opening,settle=par[:6]
        start=max(0,a-int(length));dwell=int(settle);app=np.clip((fr-start)/max(3,a-start-dwell),0,1)
        blend=ease(app);height=(1-ease((fr-(a-dwell-11))/11))*alt
        ww=W.copy();basepos=W[a,:3,3]+height[:,None]*aw+(1-blend[:,None])*lat*rad
        weight=ease((fr-start+17)/17)*(fr<a);desrot=W[a,:3,:3]
        ww[:,:3,3]+=(basepos-W[:,:3,3])*weight[:,None]
        delta=R.from_matrix(W[:,:3,:3].transpose(0,2,1)@desrot).as_rotvec()
        ww[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(delta*weight[:,None]).as_matrix();x=base.copy()
        # Place all distal segments into the already registered closing pose, then open away symmetrically.
        fingers(x,js,base[a,js,:3,:3],weight);op=opening*weight*(1-ease((fr-a+dwell+6)/max(6,dwell+6)))
        fingers(x,js,rest,op)
        amount=np.clip((truth-truth[a])/max(.05,abs(truth[b-1]-truth[a])),-1,1)*ease((b+14-fr)/15);Q=R.from_rotvec(aw*spin*amount[:,None]).as_matrix()
        ww[:,:3,3]=center+(Q@(ww[:,:3,3]-center)[:,:,None])[:,:,0];ww[:,:3,:3]=Q@ww[:,:3,:3]
        if len(par)>6:
            radial,tangential,offset_height,pre_spin=par[6:];eng=ease((fr-a+11)/11)*ease((b+9-fr)/10)
            ww[:,:3,3]+=eng[:,None]*(radial*rad+tangential*tangent+offset_height*aw)
            extra=ease((fr-start+5)/10)*(1-ease((fr-a+4)/6))*pre_spin
            tilt=R.from_rotvec(aw*extra[:,None]).as_matrix();ww[:,:3,3]=center+(tilt@(ww[:,:3,3]-center)[:,:,None])[:,:,0];ww[:,:3,:3]=tilt@ww[:,:3,:3]
        realize(x,g,side,ww);return x
    def simulate(x,count):
        gg=fk(x,prior['parents'],z['world_transform']);pts,ar,sl=pad_points(k,z,gg,M,count)
        act,hit,peak=run_trial(pts,axis,c,radius,field,.65,True,area=ar,slices=sl);err=np.rad2deg(act-truth)
        return dict(terminal=float(err[-1]),pre=float(np.max(abs(err[:a+1]))),rmse=float(np.sqrt(np.mean(err**2))),contact=float(hit[move].mean()))
    def loss(q):
        return q['rmse']+.65*abs(q['terminal'])+1.6*q['pre']+30*max(0,.94-q['contact'])
    admissible=V in ('overnight_knob_balanced','overnight_knob_wrench')
    target=target_for(Geometry(run,dict(specs[k]['input'],key=k)),e,z)
    def mesh_valid(x):
        gg=fk(x,prior['parents'],z['world_transform'])
        for t in np.unique(np.r_[a,np.linspace(a,b-1,20,dtype=int),b-1]):
            pt=sk.points(gg[t]);sc,inv=target(t);opp,npad,gap=contact(pt,sk,sc,inv,'opposition')
            if not opp or crossings(pt,sk,gg[t],side):return False
            sd=sc.compute_signed_distance(tensor(pt*.001@inv[:3,:3].T+inv[:3,3]),nthreads=1,nsamples=3).numpy()
            if sd.min()<-.0035:return False
        return True
    d=folder/V/k;d.mkdir(parents=True,exist_ok=True);trials=[];ranks=[]
    rng=qmc.Halton(6,scramble=True,seed=654).random(45);lo=np.array([18,.025,0,-.16,0.,1]);hi=np.array([55,.13,.055,.16,.65,9])
    cases=np.vstack(([34,.070,.03,0,.35,3],[38,.09,0,0,0,2],lo+rng*(hi-lo)))
    if admissible:
        seed=read(folder/'overnight_knob_approach'/k/'config.json')['approach_parameters']
        fixed=np.array(cases,copy=True);fixed[:,3]=0
        extra=np.tile(seed,(9,1));extra[:,3]=np.linspace(0,seed[3],9)
        cases=np.vstack((extra,fixed,cases))
    if V=='overnight_knob_wrench':
        seed=np.array(read(folder/'overnight_knob_balanced'/k/'config.json')['approach_parameters'])
        draws=qmc.Sobol(10,scramble=True,seed=852).random_base2(9)*2-1
        ranges=np.array([9,.032,.025,.078,.24,3,.0028,.0027,.0025,.20])
        center10=np.r_[seed,0.,0.,0.,0.]
        cases=np.vstack((center10,center10+draws*ranges))
        cases[:,:3]=np.clip(cases[:,:3],[14,.011,-.02],[65,.17,.08]);cases[:,4:6]=np.clip(cases[:,4:6],[0.,0.],[.8,14])
    for par in cases:
        x=candidate(par)
        if admissible and not mesh_valid(x):continue
        q=simulate(x,12);trials.append(dict(params=par.tolist(),screen=q));ranks.append((loss(q),par))
    if not ranks:return
    best=None
    for _,par in sorted(ranks,key=lambda z:z[0])[:28 if V=='overnight_knob_wrench' else 9]:
        x=candidate(par);q=simulate(x,1000);score=loss(q)
        if V=='overnight_knob_wrench':score+=18*max(0,q['pre']-2.)+12*max(0,abs(q['terminal'])-6)
        if best is None or score<best[0]:best=(score,x,par,q)
    _,x,par,q=best;np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(key=k,worker_sha256=sha(d/'worker.npz'),parent=parent,parent_sha256=sha(src),solver_sha256=sha(__file__),approach_parameters=par.tolist(),dense=q,screen=trials)))
    evaluate(k,V);assess((V,k));summ=summarize(k,V);res=measure(k,V,model);print(k,summ['geometry_reasons'],summ['world_accel_p99'],q,res['trials']['1000-0.65-hand1'],flush=True)
def safe_run(k):
    try:solve(k)
    except Exception:(HERE/(k+'.approach-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    keys=[k for k in plan if 'hearth' in k]
    if V=='overnight_knob_wrench':keys=['rotate_the_right_hearth_right_arm_clockwise','rotate_the_right_hearth_left_arm_counterclockwise','rotate_the_right_hearth_right_arm_counterclockwise']
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe_run,keys))
