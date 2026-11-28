"""Distribute the unloaded reach over the available source time while pinning every loaded frame."""
from registered_stove_grip import *
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Slerp
def solve(k='rotate_the_right_hearth_right_arm_clockwise'):
    parent='overnight_lateral_stove';variant='overnight_smooth_stove'
    tri,T,info=bind(k);src=worker_path(k,parent);cfg=read(src.with_name('config.json'));z=dict(np.load(src));x=z['local'];s='R';e=specs[k]['windows'][0];a=e['start'];ts=np.arange(len(x));g=fk(x,prior['parents'],z['world_transform']);wr=names.index('R_Hand');model=rig(k)
    from knob_skin import pad_points
    from knob_phase import simulator
    js=[j for j,n in enumerate(names) if n.startswith('R_') and np.ptp(x[:,j,:3,:3],axis=0).max()>1.e-6];rot=[Slerp(ts,R.from_matrix(x[:,j,:3,:3])) for j in js];bank=[]
    for expand in (5,8,12,16,22):
        for sub in (1,2,3):
            knots=[0,65,110-expand,135-expand,138-sub,140];source=[0,65,110,135,138,140];ztime=PchipInterpolator(knots,source)(ts[:a]);y=x.copy()
            for j,sp in zip(js,rot):y[:a,j,:3,:3]=sp(ztime).as_matrix()
            gg=fk(y,prior['parents'],z['world_transform']);ac=np.linalg.norm(np.diff(gg[:,wr,:3,3],n=2,axis=0),axis=1)*1000
            P,area,sl=pad_points(k,z,gg,model[-2],1000);fn=simulator(model,area,sl);ang,hits,peak=fn(P,.65);dev=np.rad2deg(ang-model[1]);pre=float(np.abs(dev[:a+1]).max())
            rank=(int(pre>2.9)+int(np.quantile(ac,.99)>11.5)+int(np.abs(dev[-1])>7),pre+.3*ac.max()+.8*np.quantile(ac,.99)+np.abs(dev[-1]))
            bank.append((rank,y,dict(phase_frames=knots,source_pose_indices=source,peak_mm_frame2=float(ac.max()),p99_mm_frame2=float(np.quantile(ac,.99)),unloaded_turn_deg=pre)))
    _,y,recipe=min(bank,key=lambda v:v[0]);assert np.array_equal(y[a:],x[a:])
    d=folder/variant/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=y));(d/'config.json').write_text(json.dumps(dict(parent=parent,worker_sha256=sha(d/'worker.npz'),parent_sha256=sha(src),scene_override=info,root_offset_m=cfg['root_offset_m'],solver_sha256=sha(__file__),approach=recipe)))
    evaluate(k,variant);assess((variant,k));res=measure(k,variant,model);q=summarize(k,variant);print(recipe,res['trials']['1000-0.65-hand1'],q['geometry_reasons'],flush=True)
    if not q['geometry_reasons'] and res['trials']['1000-0.65-hand1']['passed']:render(k,variant)
