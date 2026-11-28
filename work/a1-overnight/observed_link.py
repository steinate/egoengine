"""Recover local reconstruction jitter from head RGB only. Evaluate with independent wrist RGB."""
from articulation_flow import task,D,HERE,np,json,Path,ProcessPoolExecutor
from scipy.ndimage import binary_closing,binary_dilation,label
from scipy.optimize import least_squares
from hashlib import sha256
KEYS=['open_the_microwave_left_arm','open_the_microwave_left_arm_part1','heat_the_food_in_the_microwave','push_the_storagefurniture_right_arm_top']
def recover(k):
    src=HERE/'rgb_dense'/(k+'.json')
    if not src.is_file():task(k,True)
    data=json.loads(src.read_text());cams=data['observations'];head={r['f']:r for r in cams['head']};wrist={r['f']:r for c,rows in cams.items() if c.startswith('hand_') for r in rows};d=D/k;mp=d/'q-tracked.npy';qraw=np.load(mp);unit=1000 if data['unit']=='mm' else 180/np.pi;q=qraw*unit;ds=np.diff(q);proposed=q.copy()
    candidates=np.zeros(len(ds),bool)
    for i,r in head.items():
        lo,hi=r['recorded_relative_iqr'];step=r['recorded_relative_step']
        candidates[i]= r['points']>=7 and abs(step-ds[i])>max(1.35 if unit<100 else 2.5,2*(hi-lo)) and r['median_error_original_px']>2 and r['median_error_original_px']>1.7*r['median_error_filtered_px']
    groups,n=label(binary_dilation(binary_closing(candidates,structure=np.ones(4)),structure=np.ones(7)));results=[]
    def resid(row,deg):
        return np.asarray(row['projection_rate_px_per_unit'])*deg-np.asarray(row['observed_minus_static_px'])
    for idx in range(1,n+1):
        indices=np.flatnonzero(groups==idx);a,b=indices[0],indices[-1]+1
        if b-a<5 or sum(candidates[a:b])<2:continue
        pairs=[(i,head[i]) for i in range(a,b) if i in head and head[i]['points']>=7]
        keep=[i for i in range(a,b) if i in wrist and wrist[i]['points']>=6]
        if len(pairs)<.70*(b-a) or len(keep)<max(4,.50*(b-a)):continue
        def objective(x):
            curve=np.r_[q[a],x,q[b]];step=np.diff(curve)
            data_res=[resid(row,step[i-a]).ravel()/np.sqrt(len(row['observed_minus_static_px'])) for i,row in pairs]
            return np.concatenate([*data_res,.24*np.diff(curve,2),.045*(x-q[a+1:b])])
        x=least_squares(objective,q[a+1:b],loss='soft_l1',f_scale=.7,ftol=2e-5,max_nfev=120).x
        alt=np.r_[q[a],x,q[b]];dq=np.diff(alt)
        def stats(tab,index,changed):
            return np.array([np.median(np.linalg.norm(resid(tab[i],dq[i-a] if changed else ds[i]),axis=1)) for i in index])
        headix=[i for i,row in pairs];oldh,newh=stats(head,headix,False),stats(head,headix,True);oldw,neww=stats(wrist,keep,False),stats(wrist,keep,True)
        impact=np.abs(dq[keep-a]-ds[keep]) if isinstance(keep,np.ndarray) else abs(dq[np.asarray(keep)-a]-ds[keep])
        chosen=impact>(.6 if unit<100 else 1.)
        ok=(chosen.sum()>=3 and neww[chosen].mean()<.65*oldw[chosen].mean() and np.mean(neww[chosen]<oldw[chosen])>=.75 and newh.mean()<.74*oldh.mean() and (neww-oldw).max()<max(6.,np.max(oldw)*.22))
        def met(err):return [round(float(err.mean()),3),round(float(np.quantile(err,.90)),3)]
        rec=dict(bounds=[int(a),int(b)],extreme_frames=int(candidates[a:b].sum()),withheld_steps=len(keep),independently_confirmed=bool(ok),head_old_px=met(oldh),head_new_px=met(newh),wrist_old_px=met(oldw),wrist_new_px=met(neww),wrist_improved_steps=int((neww<oldw).sum()),peak_q_correction=float(max(abs(alt-q[a:b+1]))))
        results.append(rec)
        if ok:proposed[a+1:b]=x
    output=HERE/'rgb_refit'/k;output.mkdir(exist_ok=True,parents=True);np.savez_compressed(output/'observed.npz',registered_q=qraw,head_rgb_local_refit=proposed/unit)
    report=dict(key=k,source_sha256=sha256(mp.read_bytes()).hexdigest(),source_unit=data['unit'],updated_frames=int((abs(proposed-q)>1e-7).sum()),tests=results,method='Head RGB feature flow with calibrated relative camera movement on native link. Fixed boundary q for every fit. Wrist camera is held out. Independent diagnostic reconstruction only; does not replace the original playback.')
    (output/'observed.json').write_text(json.dumps(report));print(k,report['updated_frames'],results,flush=True)
def safe(k):
    try:recover(k)
    except Exception:
        import traceback
        print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:list(ex.map(safe,KEYS))
