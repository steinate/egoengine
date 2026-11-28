"""Remove brief free-reach joint excesses without modifying any contact-window pose."""
from anatomic_elbow import *
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
V='overnight_unloaded_bounds'
def solve(k,parent='overnight_girdle_trajectory',version=V):
    src=worker_path(k,parent)
    if not src.is_file():return
    z=dict(np.load(src));x=z['local'].copy();rec={};fr=np.arange(len(x))
    for s in 'LR':
        active=np.zeros(len(x),bool)
        for e in specs[k]['windows']:
            if e['side'][0].upper()==s:active[e.get('start',e.get('begin')):e.get('end_exclusive',e.get('end'))]=True
        fade=np.ones(len(fr)) if not active.any() else np.clip(np.min(abs(fr[:,None]-fr[active]),axis=1)/7,0,1)
        orig=x.copy()
        for j,nm in enumerate(names):
            if not nm.startswith(s+'_') or nm[2:] not in ('Upperarm','Forearm','Hand','Clavicle'):continue
            limit=np.deg2rad(limits(nm)[0]-.25);rest=prior['rest'][j,:3,:3];rv=R.from_matrix(rest.T@x[:,j,:3,:3]).as_rotvec();ang=np.linalg.norm(rv,axis=1)
            v=np.maximum(0,ang-limit)*~active
            if not np.any(v):continue
            v=np.maximum(v,gaussian_filter1d(maximum_filter1d(v,5),1.1))*fade;v=np.minimum(v,ang)
            free=~active;x[free,j,:3,:3]=rest@R.from_rotvec(rv[free]*(1-v[free]/np.maximum(ang[free],1e-10))[:,None]).as_matrix()
            rec[nm]=dict(corrected=spans(v>.0001),max_correction_deg=float(np.rad2deg(v.max())))
        assert np.array_equal(x[active],orig[active])
    if not rec:return
    out=folder/version/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x));cfg=read(src.with_name('config.json'))
    (out/'config.json').write_text(json.dumps(dict(**({'scene_override':cfg['scene_override']} if cfg.get('scene_override') else {}),parent=parent,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),root_offset_m=cfg['root_offset_m'],solver_sha256=sha(__file__),corrections=rec)))
    evaluate(k,version);assess((version,k));audit_part((k,version));support((k,version))
    if 'microwave' in k:
        import appliance,appliance_witness
        appliance.audit(k,version);appliance_witness.check(k,version)
    q=summarize(k,version);print(k,q['geometry_reasons'],q['world_accel_p99'],flush=True)
if __name__=='__main__':
    for k in plan:
        if not plan[k]['freeze']:solve(k)
