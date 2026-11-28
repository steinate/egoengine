"""Measure final Worker axes, movement, and contact-pad drift against the common pre-IK seed."""
from body import *
from contact import skin_points
def receipt(k):
    dr=root/'final'/k;d=dict(np.load(dr/'worker.npz'));c=read(reg/k/'config.json');pre=dict(np.load(reg/k/'pre-ik-worker.npz'))
    g,g0=[h.fk(x['local'],x['world_transform']) for x in (d,pre)]
    sha=hashlib.sha256((dr/'worker.npz').read_bytes()).hexdigest();t=np.arange(len(g))/30
    measure_v,idx=measure(h,d['local'],t);details={}
    for s in 'LR':
        hold=np.zeros(len(g),bool)
        for b,z in c['idle_arm_solution']['sides'][s]['contacts']:hold[b:z]=1
        v=np.linalg.norm(skin_points(run,s,g)-skin_points(run,s,g0),axis=2)*1000;ang=np.abs(humeral(h,d['local'],s))
        details[s]=dict(landmarks=dict(hold_max_mm=float(v[hold].max(initial=0)),hold_p95_mm=float(np.percentile(v[hold],95)) if hold.any() else 0.,max_mm=float(v.max()),p95_mm=float(np.percentile(v,95)),contact_frames=int(hold.sum())),humerus=dict(peak_deg=float(ang.max()),frame=int(ang.argmax()),over_90_frames=int(sum(ang>90))))
    write(dr/'native.json',dict(scores=measure_v.round(3).tolist(),worst_frames=idx.tolist(),sides=details))
    write(dr/'axes.json',dict(worker=sha,before=evaluate(h,pre['local']),after=evaluate(h,d['local'])))
if __name__=='__main__':
    for p in (root/'final').glob('*/worker.npz'):
        if not p.with_name('axes.json').exists():receipt(p.parent.name)
