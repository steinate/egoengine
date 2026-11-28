"""Independent whole-episode scan, including the withdrawal after the source contact label ends."""
from fit_surface import *
k='heat_the_food_in_the_microwave';r=next(r for r in rows if r['key']==k);m=r['config']['views']['tasks']['input'];cfg=read(root/'smooth'/k/'config.json');z=np.load(root/'smooth'/k/'worker.npz');g=fk(z['local'],prior['parents'],z['world_transform']);geom=Geometry(run,dict(m,key=k));h,ht=shell_geometry(m);out={};ids=np.arange(len(g))
for side in 'RL':
    sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side);fs=np.load(run/'a1-slender-grip'/('skin-'+side+'.npz'))['tri'];edges=np.unique(np.sort(np.concatenate([fs[:,[0,1]],fs[:,[1,2]],fs[:,[2,0]]]),axis=1),axis=0)
    e=next(e for e in r['config']['interaction_windows'] if e['side'][0].upper()==side);sc,inv=surface(geom,e);counts=[];shell=[];depths=[]
    for f,gg in enumerate(g):
        w=sk.points(gg)*.001;sign=0;depth=0;sh=0
        for tgt,M,other in [(sc,inv[f],False),(h,ht[f],True)]:
            v=w@M[:3,:3].T+M[:3,3];ds=tgt.compute_distance(tensor(v),nthreads=1).numpy()
            if ds.min()>.012:continue
            ed=edges[ds[edges].min(1)<.018];hit=raycross(tgt,v,ed) if len(ed) else 0
            if other:sh=hit
            else:
                sign=hit
                if hit>=3:depth=max(0,-tgt.compute_signed_distance(tensor(v),nthreads=1,nsamples=3).numpy().min()*1000)
        counts.append(sign);depths.append(depth);shell.append(sh)
    out[side]={'target_ranges':runs((np.array(counts)>=3)&(np.array(depths)>=4),ids,3),'housing_ranges':runs(np.array(shell)>=4,ids,4),'shallow_crossings':runs(np.array(counts)>=3,ids,3),'max_target_depth_mm':float(max(depths))}
(root/'whole-episode.json').write_text(json.dumps(out));print(out,flush=True)
