"""Full-frame independent geometry gates for releases from the Worker hand fitter."""
from review import *
from scipy.spatial import ConvexHull
from scipy.ndimage import label
def spans(mask,n=1):
    ids=np.flatnonzero(np.diff(np.r_[False,mask,False]))
    return [[int(i),int(j)-1] for i,j in zip(ids[::2],ids[1::2]) if j-i>=n]
def qualify(k,variant):
    row=specs[k];m=row['input']
    src=Path(m['worker']) if variant=='before' else folder/({'after':'candidate'}.get(variant,variant))/k/'worker.npz'
    out=folder/'gates'/variant/(k+'.json');out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and read(out)['sha']==sha(src):return
    z=np.load(src);baseline=np.load(m['worker'])
    garment={'jacket_vertex_ids','jacket_local_offsets'} if variant in ('overnight_jacket_clearance','overnight_garment_fit','overnight_tailored_jacket') else set()
    if variant=='overnight_tailored_jacket':
        garment |= {'covered_skin_ids','covered_skin_offsets'}
        idx=z['covered_skin_ids'];off=z['covered_skin_offsets']
        assert idx.dtype.kind in 'iu' and idx.min()>=0 and idx.max()<14164 and len(np.unique(idx))==len(idx)
        assert off.shape==(len(z['local']),len(idx),3) and np.isfinite(off).all() and np.linalg.norm(off,axis=2).max()<1.76
    assert set(z.files)==set(baseline.files)|garment
    assert all(np.array_equal(z[n],baseline[n]) for n in baseline.files if n!='local')
    if garment:
        ids=z['jacket_vertex_ids'];delta=z['jacket_local_offsets']
        assert ids.dtype.kind in 'iu' and len(np.unique(ids))==len(ids) and ids.min()>=0 and ids.max()<3751
        assert delta.shape==(len(z['local']),len(ids),3) and np.isfinite(delta).all()
        assert np.linalg.norm(delta,axis=2).max()<(4.81 if variant=='overnight_garment_fit' else 2.11)  # native centimetres

    positions=z['local'][...,:3,3];reference=baseline['local'][...,:3,3]
    if variant=='overnight_cups_supported_elbow':
        recipe=read(src.with_name('config.json'));parent=folder/recipe['parent']/k/'worker.npz'
        assert k=='organize_the_colorful_cups' and recipe['parent']=='overnight_cups_supported_pair' and sha(parent)==recipe['parent_sha256']
        qualify(k,recipe['parent'])
        with np.load(parent) as seed:
            assert np.array_equal(positions,seed['local'][...,:3,3])
            fixed=[i for i,n in enumerate(names) if n not in ('R_Upperarm','R_Forearm','R_Hand')]
            assert np.array_equal(z['local'][:,fixed],seed['local'][:,fixed])
    elif variant in ('overnight_cups_handle_load','overnight_cups_handle_load_pinch1','overnight_cups_handle_load_pinch-1','overnight_cups_handle_load_pinch2','overnight_cups_handle_load_pinch3','overnight_cups_free_fingers','overnight_cups_spider_full','overnight_cups_supported_pair'):
        recipe=read(src.with_name('config.json'))
        assert k=='organize_the_colorful_cups' and recipe['parent']=='overnight_cups_clearance_1'
        parent=folder/recipe['parent']/k/'worker.npz'
        assert sha(parent)==recipe['parent_sha256']
        qualify(k,recipe['parent'])
        with np.load(parent) as seed:
            assert np.array_equal(positions,seed['local'][...,:3,3])
            fixed=[i for i,n in enumerate(names) if not (n[:2] in ('R_','L_') and (n[2:] in ('Clavicle','Upperarm','Forearm','Hand') or n[2:-1] in ('Thumb','Index','Mid','Ring','Pinky') and n[-1] in '123'))]
            assert np.array_equal(z['local'][:,fixed],seed['local'][:,fixed])
            if variant=='overnight_cups_free_fingers':
                moving={i for r in recipe['events'] for i in r.get('joints',[])}
                others=[i for i in range(len(names)) if i not in moving]
                assert all(names[i].split('_')[-1][:-1] in ('Ring','Pinky') for i in moving)
                assert np.array_equal(z['local'][:,others],seed['local'][:,others])
    elif variant.startswith('overnight_cups_clearance_'):
        recipe=read(src.with_name('config.json'))
        assert k=='organize_the_colorful_cups' and recipe['parent']=='overnight_planted_stance'
        parent=folder/recipe['parent']/k/'worker.npz';assert sha(parent)==recipe['parent_sha256']
        qualify(k,recipe['parent'])
        with np.load(parent) as seed:
            assert np.array_equal(positions,seed['local'][...,:3,3])
            idx=[j for j,name in enumerate(names) if name.split('_',1)[-1] not in ('Clavicle','Upperarm','Forearm','Hand')]
            assert np.array_equal(z['local'][:,idx],seed['local'][:,idx])
    elif variant=='overnight_planted_stance':
        recipe=read(src.with_name('config.json'))
        source=folder/recipe['parent']/k/'worker.npz'
        assert sha(source)==recipe['parent_sha256']
        with np.load(source) as seed:
            base=seed['local'];world=seed['world_transform']
            root=int(np.flatnonzero(prior['parents']<0)[0]);bones=np.arange(positions.shape[1])!=root
            assert np.array_equal(positions[:,bones],reference[:,bones])
            actual=(world[...,:3,:3]@(positions[:,root]-base[:,root,:3,3])[...,None])[...,0]
            total=(world[...,:3,:3]@(positions[:,root]-reference[:,root])[...,None])[...,0]
            expected=np.asarray(recipe['world_hip_shift_m'])
            assert expected.shape==actual.shape and np.allclose(actual,expected,atol=1e-6,rtol=0)
            assert np.linalg.norm(actual,axis=1).max()<.19 and np.linalg.norm(total,axis=1).max()<.25
            assert np.linalg.norm(np.diff(actual,n=2,axis=0),axis=1).max()<.004
            a=fk(z['local'],prior['parents'],world);b=fk(base,prior['parents'],world)
            for side in 'LR':
                j=names.index(side+'_Foot')
                assert np.linalg.norm(a[:,j,:3,3]-b[:,j,:3,3],axis=1).max()<.0008
                assert np.max(np.abs(a[:,j,:3,:3]-b[:,j,:3,:3]))<.0002
    elif (variant.startswith('overnight_') and src.with_name('config.json').is_file() and 'root_offset_m' in read(src.with_name('config.json'))) or variant.startswith('overnight_drawer_stance_') or variant in ('overnight_material_stance','overnight_skinned_elbow','overnight_girdle_trajectory','overnight_low_elbow','overnight_table_stance','overnight_table_polish','overnight_jacket_clearance','overnight_garment_fit','overnight_tailored_jacket','overnight_dual_stance','overnight_slider_pad_sharing','overnight_unloaded_bounds','overnight_surface_servo') and 'root_offset_m' in read(src.with_name('config.json')) or variant in ('overnight_drawer_press','overnight_stance_reach') or (variant=='overnight_door_escape' and read(src.with_name('config.json')).get('parent')=='overnight_drawer_press'):
        # Only the human's static stance can change; check the recorded offset and every bone length.
        root=int(np.flatnonzero(prior['parents']<0)[0])
        bones=np.arange(positions.shape[1])!=root
        assert np.array_equal(positions[:,bones],reference[:,bones])
        offset=(z['world_transform'][...,:3,:3]@(positions[:,root]-reference[:,root])[...,None])[...,0]
        recipe=read(src.with_name('config.json'));expected=recipe.get('root_offset_m')
        if expected is None:expected=recipe['fit']['root_offset_m']
        assert np.linalg.norm(expected)<.25 and np.allclose(offset,expected,atol=1.e-6,rtol=0)
    else:
        assert np.array_equal(positions,reference)
    g=fk(z['local'],prior['parents'],z['world_transform']);geo=Geometry(run,dict(m,key=k))
    facts=[];table={};hands={}
    corners=tables[k].get('corners')
    for s,sk in skins.items():
        P=np.stack([sk.points(v)*.001 for v in g]);hands[s]=P
        if corners is not None and len(corners):
            corners=np.array(corners);eq=ConvexHull(corners[:,:2]).equations;mask=[]
            for t in range(0,len(P),64):
                v=P[t:t+64];side=(v[...,:2]@eq[:,:2].T+eq[:,2]).max(-1)
                mask.extend((np.minimum(-side,np.median(corners[:,2])-v[:,:,2]).max(1)>.006).tolist())
            table[s]=spans(mask,4)
    for index,e in enumerate(row['windows']):
        s=e['side'][0].upper();sk=skins[s];target=target_for(geo,e,z);a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
        mesh=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri']
        ed=np.unique(np.sort(np.concatenate([mesh[:,[0,1]],mesh[:,[1,2]],mesh[:,[2,0]]]),axis=1),axis=0)
        hits0=[];maxdeep=0;near=[];T=[];witness=None;start=max(0,a-20)
        # Keep independently computed motion onset separate for conveyor belt transport.
        for f in range(start,b):
            tree,M=target(f);v=hands[s][f]@M[:3,:3].T+M[:3,3]
            ds=tree.compute_distance(tensor(v),nthreads=1).numpy()
            near.append(ds.min());T.append(np.linalg.inv(M))
            if f==a:
                p=hands[s][f,sk.tip[1]].mean(0)@M[:3,:3].T+M[:3,3]
                witness=tree.compute_closest_points(tensor(p[None]),nthreads=1)['points'].numpy()[0]
            flag=False
            if ds.min()<.012:
                edges=ed[ds[ed].min(1)<.019]
                if len(edges) and raycross(tree,v,edges)>=3:
                    if 'vertex' in e:flag=True
                    else:
                        depth=max(0,-float(tree.compute_signed_distance(tensor(v),nthreads=1,nsamples=3).numpy().min())*1000);maxdeep=max(maxdeep,depth);flag=depth>=4
            hits0.append(flag)
        late=None
        if 'vertex' not in e and len(T)>6:
            T=np.array(T);track=T[:,:3,:3]@witness+T[:,:3,3];delta=np.diff(track,n=1,axis=0);speed=np.linalg.norm(track[3:]-track[:-3],axis=1)
            if 'conveyor' in k:speed=track[3:,2]-track[:-3,2]
            mov=np.r_[speed>.003,[False]*3];on=e.get('motion_onset',e.get('source_onset',a))
            for i,j in spans(mov,3):
                if abs(start+i-on)>25 or i<=2:continue
                nn=np.array(near[max(0,i-5):i+3])
                if np.min(nn)>.012:late=start+i
                break
        facts.append(dict(index=index,penetration=[[u+start,v+start] for u,v in spans(hits0,3)],peak_mm=round(maxdeep,2),early_motion=late))
    from grade import joint_limits
    res=dict(key=k,sha=sha(src),variant=variant,events=facts,table=table,joints=joint_limits(src))
    out.write_text(json.dumps(res))
def one(job):
    try:qualify(*job)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    variants=args[0].split(',');ks=args[1:] or list(specs)
    with ProcessPoolExecutor(8) as pool:list(pool.map(one,[(k,v) for k in ks for v in variants if v=='before' or not k.startswith('pour_')]))
