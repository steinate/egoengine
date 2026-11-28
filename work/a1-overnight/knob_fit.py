"""Tune the Worker's grasp and approach against a passive knob, then rerun full skin and mesh checks."""
from knob_skin import *
from lock import realize,ease,fingers
from scipy.stats import qmc
from concurrent.futures import ProcessPoolExecutor
V='overnight_knob_fit'

def fit(k):
    if not specs[k]['windows'][0].get('object'):return
    model=rig(k);e,truth,axis,c,radius,fiterr,M,field=model;s=e['side'][0].upper();sk=skins[s];a=e['start'];b=e['end_exclusive'];times=np.unique(np.r_[a,a+1,np.linspace(a,b-1,16).astype(int)])
    vs=[]
    for v in dict.fromkeys([plan[k]['variant'],'overnight_polish','overnight_joint','overnight_supported','overnight_contact','overnight_balance']):
        p=worker_path(k,v)
        if not p.is_file() or not (HERE/'scores'/v/(k+'.json')).exists():continue
        q=summarize(k,v)
        if q['geometry_reasons'] or max(q['world_accel_p99'].values())>12:continue
        rr=measure(k,v,model,full=False)['trials'];rec=rr.get('1000-0.65-hand1',rr['24-0.65-hand1'])
        vs.append((rec['rmse_deg']+.6*abs(truth[-1]*180/np.pi-rec['final_deg']),v))
    if not vs:return
    vs=sorted(vs)[:2];hist=[];bestlist=[]
    for _,v in vs:
        z=dict(np.load(worker_path(k,v)));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);W=G[:,names.index(s+'_Hand')];n=len(x);fr=np.arange(n);world=np.linalg.inv(M)
        origin=(world@np.r_[c,1.])[:,:3];axisw=np.einsum('fij,j->fi',world[:,:3,:3],axis)
        rel=W[:,:3,3]-origin;rad=normalize(rel-axisw*(rel*axisw).sum(1,keepdims=True));lateral=np.cross(axisw,rad)
        contact_ramp=ease((fr-a+14)/15)*ease((b+13-fr)/15)
        pre=ease((fr-a+55)/17)*(1-ease((fr-a+14)/15))
        amount=(truth-truth[a])/max(.05,abs(truth[b-1]-truth[a]));amount=np.clip(amount,-1,1)
        geo=Geometry(run,dict(specs[k]['input'],key=k));target=target_for(geo,e,z)
        js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        draws=qmc.Halton(d=6,scramble=True,seed=372).random(52)
        lo=np.array([-.004,-.004,-.0035,-.15,-.20,0]);hi=np.array([.004,.004,.0035,.15,.20,.030])
        cases=np.vstack([np.zeros(6),lo+draws*(hi-lo)])
        for par in cases:
            xx=x.copy();ax,rr,ss,curl,bias,retreat=par;Q=R.from_rotvec(axisw*(bias*amount*contact_ramp)[:,None]).as_matrix()
            wn=W.copy();wn[:,:3,:3]=Q@W[:,:3,:3];wn[:,:3,3]=origin+(Q@rel[:,:,None])[:,:,0]+contact_ramp[:,None]*(ax*axisw+rr*rad+ss*lateral)+pre[:,None]*retreat*rad
            realize(xx,G,s,wn)
            if curl:
                bend=np.zeros((n,len(js),3));bend[:,:,2]=(-1 if s=='L' else 1)*curl*contact_ramp[:,None]*np.tile([.45,1.,.65],5)
                xx[:,js,:3,:3]=xx[:,js,:3,:3]@R.from_rotvec(bend.reshape(-1,3)).as_matrix().reshape(n,len(js),3,3)
            gg=fk(xx,prior['parents'],z['world_transform']);bad=0
            for f in times:
                pt=sk.points(gg[f]);sc,inv=target(f);ct,npad,gap=contact(pt,sk,sc,inv,'opposition')
                if crossings(pt,sk,gg[f],s) or not ct:bad+=1;break
                ds=sc.compute_signed_distance(tensor(pt*.001@inv[:3,:3].T+inv[:3,3]),nthreads=1,nsamples=3).numpy()
                if ds.min()<-.003:bad+=1;break
            if bad:continue
            pts,ar,sl=pad_points(k,z,gg,M,24);act,hit,peak=run_trial(pts,axis,c,radius,field,.65,True,area=ar,slices=sl)
            err=np.rad2deg(act-truth);move=abs(np.diff(truth))>np.deg2rad(.12);contact_frac=np.mean(hit[move]);rmse=float(np.sqrt(np.mean(err**2)))
            value=rmse+.55*abs(err[-1])+28*max(0,.95-contact_frac)
            row=dict(parent=v,params=par.tolist(),rmse=rmse,angle_error=float(err[-1]),moving_contact=float(contact_frac),score=float(value));hist.append(row)
            if len(bestlist)<6 or value<bestlist[-1][0]:
                bestlist.append((float(value),row,dict(z,local=xx)));bestlist.sort(key=lambda u:u[0]);del bestlist[6:]
    if not bestlist:return
    ranks=[]
    for _,row,z in bestlist:
        G=fk(z['local'],prior['parents'],z['world_transform']);pts,ar,sl=pad_points(k,z,G,M,1000);out=[]
        for mu in (.45,.65):
            act,hit,pe=run_trial(pts,axis,c,radius,field,mu,True,area=ar,slices=sl)
            err=np.rad2deg(act-truth);move=abs(np.diff(truth))>np.deg2rad(.12);frac=np.mean(hit[move]);rmse=float(np.sqrt(np.mean(err**2)));out.append(float(max(abs(err[-1])/8,rmse/8,.90/max(frac,.01))))
        ranks.append((max(out),row,z))
    grade,row,z=min(ranks,key=lambda r:r[0]);d=folder/V/k;d.mkdir(exist_ok=True,parents=True);src=worker_path(k,row['parent']);np.savez_compressed(d/'worker.npz',**z)
    (d/'config.json').write_text(json.dumps(dict(key=k,parent=row['parent'],parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),contact_model_sha256=sha(HERE/'knob_skin.py'),selected=row,dense_error_index=grade,admissible_trials=hist)))
    evaluate(k,V);assess((V,k));q=summarize(k,V);rec=measure(k,V,model)
    print(k,q['geometry_reasons'],rec['reference_deg'],rec['trials']['1000-0.65-hand1'],flush=True)
def safe(k):
    try:fit(k)
    except Exception:(HERE/(k+'.knob-fit-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,[k for k in plan if 'hearth' in k]))
