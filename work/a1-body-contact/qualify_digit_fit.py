"""Check intentional finger changes against the target surface and unchanged solved wrists."""
from grasp_check import *
from validate import check
def certify(k,number,arm=False):
    src=(reg if arm else root/'final')/k;dst=root/('candidates' if arm else 'digit-fits')/str(number)/k
    if arm:inspect_grasp(k,dst)
    q=read(dst/'check.json');points=read(dst/'grasp.json')['events'];c=read(src/('config.json' if arm else 'source-config.json'))
    m=dict(c['views'][c['default_view']]['input'],key=k);geom=Geometry(run,m)
    states=[dict(np.load(p/'worker.npz')) for p in [src,dst]]
    G=[h.fk(d['local'],d['world_transform']) for d in states]
    motion=hashlib.sha256((dst/'worker.npz').read_bytes()).hexdigest()
    assert motion==q['worker']
    allowed=[j for j,n in enumerate(h.names) if any(x in n for x in ('Thumb','Index','Mid','Ring','Pinky'))]
    if not arm:
        corrected=states[1]['local'].copy()
        for side in ('L','R'):
            j=h.idx(side+'_Clavicle')
            wrist=h.idx(side+'_Hand')
            original=states[0]['local'][:,wrist,:3,:3]
            angle=Rotation.from_matrix(corrected[:,wrist,:3,:3]@original.transpose(0,2,1)).magnitude()
            assert np.max(angle)<np.deg2rad(25)
            corrected[:,wrist,:3,:3]=original
            offsets=corrected[:,j,:3,3]-states[0]['local'][:,j,:3,3]
            assert np.linalg.norm(offsets,axis=-1).max()<=.02201
            assert np.linalg.norm(np.diff(offsets,axis=0),axis=-1).max()<=.003
            corrected[:,j,:3,3]=states[0]['local'][:,j,:3,3]
        np.testing.assert_array_equal(np.delete(states[0]['local'],allowed,axis=1),np.delete(corrected,allowed,axis=1))
    if not arm:np.testing.assert_array_equal(states[0]['world_transform'],states[1]['world_transform'])
    depths=[]
    for event,me in zip(c['interaction_windows'],points):
        if 'vertex' in event:
            assert 'two_p95_mm' in me and 'vertex' in event
            continue  # An open fabric has no signed interior. Grasp uses the tracked material point.
        tree,T=surface(geom,event);side=me['side'];b=me['begin'];z=me['end']
        skin=np.load(run/'a1-joint-replan'/('skin-'+side+'.npz'));ids=np.where(np.isin(skin['dom'],allowed))[0]
        samples=[]
        for g in G:
            depth=[]
            for i in range(b,z,24):
                end=min(i+24,z);p=skin_points(run,side,g[i:end],ids); 
                if tree is None:
                    tri,track=T
                    for off,vertices in enumerate(p):
                        M=track[off+i];v=tri.reshape(-1,3)@M[:3,:3].T+M[:3,3];field=o3.t.geometry.RaycastingScene(nthreads=1)
                        field.add_triangles(v.astype('f'),np.arange(len(v),dtype='uint32').reshape(-1,3))
                        sd=field.compute_signed_distance(o3.core.Tensor(np.ascontiguousarray(vertices,'f')),nthreads=1).numpy()
                        depth.append(max(0,-sd.min())*1000)
                    continue
                local=p@T[i:end,:3,:3].transpose(0,2,1)+T[i:end,None,:3,3]
                sd=tree.compute_signed_distance(o3.core.Tensor(np.ascontiguousarray(local,'f')),nthreads=1).numpy()
                depth.extend(np.maximum(0,-sd.min(1))*1000)
            samples.append(np.array(depth))
        depths.append(dict(prior_p95=float(np.percentile(samples[0],95)),current_p95=float(np.percentile(samples[1],95)),increase_p95=float(np.percentile(samples[1]-samples[0],95))))
    shape_ok=q['peak']<=10 and q['local_excess']<=.085 and q['native_axis_excess']<=.1
    motion_ok=all(v['world_step_deg']<=7.05 and v['world_half_second_deg']<=72.05 and v['twist']<=90.02 and not v['park_intrusions'] and v['new_table_mm']<=3 for v in q['sides'].values())
    hold_ok=all(e['two_p95_mm']<=10 and e['near_p95_mm']<=10 for e in points)
    depth_ok=all(d['increase_p95']<=3 and d['current_p95']<=8 for d in depths)
    q['target_surface_validation']=dict(unchanged_proximal_pose=all(np.array_equal(np.delete(states[0]['local'],allowed,axis=1),np.delete(states[1]['local'],allowed,axis=1)) for _ in [0]),target_depths=depths,original_landmark_check_pass=q['ok'],grasp_check=hold_ok,depth_check=depth_ok)
    q['ok']=bool(shape_ok and motion_ok and hold_ok and depth_ok)
    if not arm:q['finger_refit']=q['target_surface_validation']
    write(dst/'check.json',q);print(k,q['ok'],depths,flush=True)
if __name__=='__main__':certify(sys.argv[1],int(sys.argv[2]),len(sys.argv)>3 and sys.argv[3]=='arm')
