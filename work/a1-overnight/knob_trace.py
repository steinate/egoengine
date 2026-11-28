"""Measure when an independently simulated knob first responds to the actual native fingertips."""
from knob_skin import *
def one_trace(k):
    if not specs[k]['windows'][0].get('object'):return
    v='overnight_knob_fit' if worker_path(k,'overnight_knob_fit').exists() else plan[k]['variant']
    src=worker_path(k,v);z=np.load(src);e,truth,axis,c,radius,fiterr,M,field=rig(k);G=fk(z['local'],prior['parents'],z['world_transform'])
    pts,area,sl=pad_points(k,z,G,M,1000);act,hit,peak=run_trial(pts,axis,c,radius,field,.65,True,area=area,slices=sl)
    a,b=e['start'],e['end_exclusive'];rec=dict(worker=sha(src),variant=v,truth_deg=np.rad2deg(truth).round(4).tolist(),actual_deg=np.rad2deg(act).round(4).tolist(),force_frames=np.flatnonzero(hit).tolist(),start=a,end=b)
    d=HERE/'knob_trace';d.mkdir(exist_ok=True);(d/(k+'.json')).write_text(json.dumps(rec))
    ix=[a,(a+b)//2,b-1,len(act)-1];print(k,np.round(np.rad2deg(act[ix]),1),np.round(np.rad2deg(truth[ix]),1),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(one_trace,[k for k in plan if 'hearth' in k]))
