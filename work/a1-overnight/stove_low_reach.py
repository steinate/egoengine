"""Reach from the inactive-side rest pose of the same Worker and keep the measured loaded pose."""
from registered_stove_grip import *
from scipy.spatial.transform import Slerp
from knob_skin import pad_points
from knob_phase import simulator
from grade import limits
from anatomic_elbow import mesh_model, clearance
from scipy.spatial import ConvexHull

def solve(k='rotate_the_right_hearth_right_arm_clockwise'):
    s='R';v='overnight_lateral_stove';parent='overnight_side_stance'
    tri,T,scene=bind(k);src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];world=z['world_transform'];g=fk(x,prior['parents'],world)
    donor=worker_path('rotate_the_left_hearth_left_arm_clockwise','overnight_side_knob');idle=np.load(donor)['local'][0]
    e=specs[k]['windows'][0];a,b=e['start'],e['end_exclusive'];fr=np.arange(len(x));js=[names.index(s+'_'+t) for t in ('Clavicle','Upperarm','Forearm','Hand')]
    js.extend(names.index(s+'_'+t+str(i)) for t in DIGITS for i in (1,2,3))
    wr=js[3];sk=skins[s];model=rig(k);inv=model[-2];eye=np.load(run/'a1-camera-release/published'/k/specs[k]['view']/'extrinsics.npz')['T_world_from_camera_usd'].reshape(-1,4,4)[0,:3,3]
    bank=[]
    # The last few approach frames already engage the real knob without pre-rotation.
    cutoff=a-5
    table=np.asarray(tables[k]['corners']);eq=ConvexHull(table[:,:2]).equations;top=np.median(table[:,2]);models=[mesh_model(s,'forearm'),mesh_model(s,'hand')]
    for initial,seed in [('rest',idle),('recorded',x[0])]:
        for span in (56,87):
            for lift in (0.,.046,.075):
                for side in (0.,.06):
                    h=ease((fr-cutoff+span)/span);end=x[cutoff,js,:3,:3];rot0=seed[js,:3,:3];rv=R.from_matrix(rot0.transpose(0,2,1)@end).as_rotvec()
                    y=x.copy();inter=rot0@R.from_rotvec((h[:,None,None]*rv).reshape(-1,3)).as_matrix().reshape(len(x),len(js),3,3);y[:cutoff,js,:3,:3]=inter[:cutoff]
                    gg=fk(y,prior['parents'],world);W=gg[:,wr].copy()
                    arch=4*h*(1-h);W[:,2,3]+=lift*arch;W[:,0,3]+=side*arch;realize(y,gg,s,W);gg=fk(y,prior['parents'],world)
                    assert np.array_equal(y[cutoff:],x[cutoff:])
                    pts,ar,sl=pad_points(k,z,gg,inv,16);fn=simulator(model,ar,sl);ang,hit,pk=fn(pts,.65);err=np.rad2deg(ang-model[1]);pre=max(abs(err[:a+1]))
                    origins=gg[:cutoff,js[1:4],:3,3];samples=np.linspace(0,1,12)
                    near=min(np.linalg.norm(origins[:,i:i+1]+(origins[:,i+1:i+2]-origins[:,i:i+1])*samples[None,:,None]-eye,axis=2).min() for i in (0,1))
                    excessive=np.maximum(0,np.rad2deg(R.from_matrix((prior['rest'][js[:4],:3,:3].transpose(0,2,1)@y[:a,js[:4],:3,:3]).reshape(-1,3,3)).magnitude()).reshape(a,4)-[limits(names[j])[0] for j in js[:4]]).max()
                    p=np.stack([sk.points(t)*.001 for t in gg[:cutoff:2]]);table_depth=np.maximum(0,np.minimum(-(p[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),top-p[:,:,2]).max())*1000
                    body=clearance(models,gg[:cutoff:2],s).min()
                    rank=(int(pre>3)+int(excessive>1)+int(near<.09)+int(table_depth>2)+int(body<-12),pre+4*abs(err[-1])+3*excessive+max(0,.15-near)*350+4*table_depth+max(0,-8-body))
                    bank.append((rank,y,dict(rest=initial,span=span,lock_from=cutoff,side_m=side,lift_m=lift,min_forearm_to_lens_m=near,pre_deg=pre)))
    _,y,rec=min(bank,key=lambda t:t[0]);d=folder/v/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=y));cfg=read(src.with_name('config.json'))
    (d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),donor_rest_sha256=sha(donor),scene_override=scene,root_offset_m=cfg['root_offset_m'],worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),approach=rec,contact_window=e)))
    evaluate(k,v);assess((v,k));q=summarize(k,v);res=measure(k,v,model);print(rec,q['geometry_reasons'],res['trials']['1000-0.65-hand1'],flush=True)
    if not q['geometry_reasons'] and res['trials']['1000-0.65-hand1']['passed']:render(k,v)
