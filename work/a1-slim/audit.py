from pinch import *
from refine import inspect
from verify import run_check, Geometry, windows
import open3d as o3
def audit(k,ver):
    root=ROOT/ver;dst=root/'final'/k;cfg=read(dst/'pinch.json');base,c,T,pts=geometry(k);b,e=c['begin'],c['end'];s=c['side'];normal=np.array(cfg['thumb_outward']);h=Rig(RUN);m=read(RUN/'a1-recorded-camera/tasks'/k/'input.json');scene,inv=Geometry(RUN,m).get(windows(m)[0]);t=np.load(RUN/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s']
    for side in 'LR':
        link=root/('skin-'+side+'.npz')
        if not link.exists():
            try:link.symlink_to(RUN/'a1-joint-replan'/link.name)
            except FileExistsError:pass
    dom=np.load(root/f'skin-{s}.npz')['dom'];stats={}
    old=np.load(base/'worker.npz');out=np.load(dst/'worker.npz')
    unchanged=[j for j,n in enumerate(h.names) if not n.startswith(s+'_')]
    np.testing.assert_array_equal(old['local'][:,unchanged],out['local'][:,unchanged])
    for name in set(old.files)-{'local'}:np.testing.assert_array_equal(old[name],out[name])
    fields=np.array([shaft(pts,y)[0] for y in np.linspace(-.17 if 'flower' in k else -.065,.065,70)]);target=np.array(cfg['surface_targets_m']);height=read(RUN/'a1-layout'/k/'fit.json')['table_corners'][0][2]
    for name,d in [('before',old),('after',out)]:
        g=h.fk(d['local'],d['world_transform']);flags=[];quant=[];gaps=[];surf=[]
        for j,fn in enumerate(cfg['digit_order']):
            ids=np.flatnonzero(dom==h.idx(s+'_'+fn+'3'));p=skin_points(RUN,s,g[b:e],ids);q=(p-T[b:e,None,:3,3])@T[b:e,:3,:3];cent=np.stack([np.interp(q[:,:,1],fields[:,1],fields[:,i]) for i in [0,1,2]],-1);direction=normal
            if 'shaft_roll_rad' in cfg and name=='after':
                direction=(Rotation.from_euler('y',np.array(cfg['shaft_roll_rad'])[b:e]).as_matrix()@normal)[:,None,:]
            side_coord=((q-cent)*direction).sum(2)*(1 if j==0 else -1)
            near=scene.compute_distance(o3.core.Tensor(np.ascontiguousarray(q,'f')),nthreads=1).numpy();distance=np.where((side_coord>.0005)&(abs(q[:,:,1]-target[j,1])<.022),near,.2).min(1)*1000
            flags.append(distance<3);quant.append(round(float(np.quantile(distance,.95)),2));gaps.append(np.round(distance,3));surf.append(q)
        good=np.asarray(flags);rot=g[:,h.idx(s+'_Hand'),:3,:3];wrist=g[:,h.idx(s+'_Hand'),:3,3];start=(wrist[b]-np.mean(target@T[b,:3,:3].T+T[b,:3,3],0))[2]
        stats[name]=dict(hold_frames=e-b,all_four_opposed_frames=int(good.all(0).sum()),opposed_at_least_two_frames=int((good[0]&(good[1:].sum(0)>=2)).sum()),digit_frames=good.sum(1).tolist(),digit_side_gap_p95_mm=quant,initial_wrist_above_shaft_mm=round(float(start*1000),2))
        if name=='after':np.savez_compressed(dst/'contacts-by-frame.npz',frame=np.arange(b,e),gap_mm=gaps,contact=good)
    baseline=np.load(m['worker']);ref=h.fk(baseline['local'],baseline['world_transform']);ck=inspect(h,RUN,k,out,ref,t,m);ck.update(method='object-relative five-pad shaft pinch; bounded temporal IK',source_sha256=m['worker_sha256'],sha256=sha(dst/'worker.npz'));write(dst/'check.json',ck);run_check(RUN,root,k)
    qa=read(dst/'verify.json');ax=evaluate(h,out['local']);write(dst/'axes.json',dict(worker=ck['sha256'],before=evaluate(h,old['local']),after=ax));hum=read(RUN/'a1-joint-replan/humeral.json')[k]
    for side in 'LR':
        v=abs(humeral(h,out['local'],side));hum['after'][side]=dict(peak_deg=round(float(v.max()),2),over_90_frames=int((v>90).sum()),frame=int(v.argmax()))
    write(dst/'shaft-check.json',stats);qa['shaft_pinch']=stats['after'];qa['original_landmark_diagnostics']=qa['reasons'].copy();qa['reasons']=[i for i in qa['reasons'] if i!='contact landmark displacement'];a=stats['after']
    if a['all_four_opposed_frames']<.9*(e-b):qa['reasons'].append('five pad opposition')
    z=np.load(RUN/'a1-recorded-camera/tasks'/k/'extrinsics.npz');p=skin_points(RUN,s,h.fk(out['local'],out['world_transform']))[b:e];C=z['T_camera_cv_from_world'][b:e];p=p@C[:,:3,:3].transpose(0,2,1)+C[:,None,:3,3];K=z['K_fx_fy_cx_cy'][b:e];uv=p[:,:,:2]/p[:,:,2:]*K[:,None,:2]+K[:,None,2:];frac=float(((p[:,:,2]>0)&(uv[:,:,0]>=0)&(uv[:,:,0]<640)&(uv[:,:,1]>=0)&(uv[:,:,1]<360)).any(1).mean())
    write(dst/'verify.json',qa);write(dst/'publication.json',dict(humeral=hum,visibility={'tasks':[dict(start=b,end=e,side=s,fraction=frac)]},release=dict(worker=ck['sha256'],kinematic_reasons=qa['reasons'],visibility_reasons=[] if frac>=.5 else ['contact outside camera'],in_frame_fraction={'tasks':frac},publish=not qa['reasons'] and frac>=.5)))
    print(k,stats,'QA',qa['reasons'],'limits',ck['limits_ok'],max(i['max_excess_deg'] for i in ax.values()),'humerus',hum['after'][s],flush=True)
if __name__=='__main__':audit(*sys.argv[1:3])
