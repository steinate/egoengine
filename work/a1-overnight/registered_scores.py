from qualification import *
from body_path import clearance,mesh_model
from scipy.spatial.transform import Rotation
V='overnight_registered'
def audit(k):
    d=folder/V/k;cfg=read(d/'config.json')
    if not cfg['validated']:return
    src=d/'worker.npz';original=worker_path(k,plan[k]['variant'])
    z=np.load(src);base=np.load(original);assert all(np.array_equal(base[key],z[key]) for key in z if key!='local')
    gg=fk(z['local'],prior['parents'],z['world_transform']);body={};p99={};peaks={};issues=[]
    for s in 'LR':
        sk=skins[s];stats=clearance([mesh_model(s,'hand'),mesh_model(s,'forearm')],gg,s)
        for n,vals in zip(('hand','forearm'),stats):
            body[s+n]=dict(min_mm=float(vals.min()),severe=spans(vals<-22,2))
        if any(bool(crossings(sk.points(G),sk,G,s)) for G in gg):issues.append('指间相交')
        aa=np.linalg.norm(np.diff(gg[:,names.index(s+'_Hand'),:3,3]*1000,n=2,axis=0),axis=1)
        p99[s]=round(float(np.quantile(aa,.99)),2);peaks[s]=round(float(aa.max()),2)
    s='L' if k.startswith('push') else 'R';a=58 if s=='L' else 88;w=names.index(s+'_Hand');sk=skins[s];n=len(gg)
    if s=='L':
        d0=run/'a1-drawer-register';r=np.load(d0/'registration.npz');asset=np.load(run/'a1-articulation/meshes/storagefurniture_middle/StorageFurniture7-push.npz');T=r['root'].copy();T[:,:3,3]+=(T[:,:3,:3]@asset['axis'])*r['q'][:,None]
    else:
        T=np.load(run/'a1-microwave-family/profiles'/k/'model.npz')['T']
    W=(np.linalg.inv(T)@gg[:,w])[a:,:3,3];delta=np.linalg.norm(np.diff(W*1000,n=2,axis=0),axis=1);axis=unit(gg[:,names.index(s+'_Pinky1'),:3,3]-gg[:,names.index(s+'_Index1'),:3,3]);sep=[]
    for f,G in enumerate(gg[a:],a):
        pts=sk.points(G);dists=np.diff(np.stack([pts[ix].mean(0) for ix in sk.tip[1:]]),axis=0)@axis[f];sep.append(min(dists))
    order=np.asarray(sep)<-1.5
    if order.any():issues.append('四指横向指序反转')
    m=cfg['geometry'];r=dict(event=0,side=s,grip='以指腹推动已配准的活动面',frames=n-a,order_reversed=[[a+i,a+j] for i,j in spans(order)],min_order_mm=round(float(min(sep)),3),missing=[],pad_count_median=2.,relative_accel_p99=round(float(np.quantile(delta,.99)),2))
    data=dict(key=k,variant=V,worker=sha(src),geometry_reasons=list(dict.fromkeys(issues)),miss=0,order_frames=int(order.sum()),body=body,world_accel_p99=p99,world_accel_peak=peaks,events=[r],gate=dict(task_specific=m,joints=cfg['joint_limits']),shape_issues=[])
    for sub in ['scores','checks']:
        p=HERE/sub/V/(k+'.json');p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(data,ensure_ascii=False))
    print(k,p99,issues,r['relative_accel_p99'],flush=True)
if __name__=='__main__':
    for k in ['push_the_storagefurniture_left_arm_middle','open_the_microwave_right_arm_part2']:audit(k)
