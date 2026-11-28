"""Continuously project small excesses in the native skeleton, then retest the whole action."""
from qualification import *
from grade import limits
from lock import R
from appliance import audit
from parts import audit_part
V='overnight_native_bounds'
def solve(k):
    if plan[k]['freeze']:return
    choices=[]
    for f in (HERE/'scores').glob('overnight*/'+k+'.json'):
        if f.parent.name in ('overnight_drawer_press',V):continue
        q=read(f);base=f.parent.name
        if set(q['geometry_reasons'])!={'关节总角超限'}:continue
        j=q['gate']['joints']
        if j['peak']>12 or max(q['world_accel_p99'].values())>13:continue
        if 'hearth' in k:
            sk=HERE/'knob_skin'/base/(k+'.json')
            if not sk.exists() or not read(sk).get('trials',{}).get('1000-0.65-hand1',{}).get('passed'):continue
        choices.append((j['peak'],base))
    if not choices:return
    peak,parent=min(choices);src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();clipped={}
    for j,nm in enumerate(names):
        if not nm.startswith(('L_','R_')):continue
        try:bound=limits(nm)[0]
        except Exception:continue
        rest=prior['rest'][j,:3,:3];vec=R.from_matrix(rest.T@x[:,j,:3,:3]).as_rotvec();ang=np.linalg.norm(vec,axis=1);th=np.deg2rad(bound)
        if np.max(ang)<th:continue
        gain=np.minimum(1,th/np.maximum(ang,1.e-9));x[:,j,:3,:3]=rest@R.from_rotvec(vec*gain[:,None]).as_matrix()
        clipped[nm]=dict(affected_frames=np.flatnonzero(ang>th).tolist(),max_excess_deg=np.rad2deg(ang.max()-th))
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=parent,source_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),joint_projection=clipped)))
    evaluate(k,V);assess((V,k));q=summarize(k,V);audit_part((k,V))
    if 'microwave' in k:audit(k,V)
    if 'hearth' in k:
        from knob_skin import measure
        test=measure(k,V);print('passive',k,test['trials']['1000-0.65-hand1'],flush=True)
    print(k,parent,q['geometry_reasons'],flush=True)
def safe_run(k):
    try:solve(k)
    except Exception:(HERE/(k+'.bounds-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe_run,plan))
