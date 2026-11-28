"""Build a passive, fixture-free diagnostic for actual airborne contact intervals on original CAD."""
from qualification import *
from scipy.spatial import ConvexHull
from mesh_parts import extract,target_id
import hashlib
sys.path.insert(0,str(run/'a1-hoi-refinement/three-task'))
from shapes import hulls
def build(k,v):
    row=specs[k];pp=worker_path(k,v)
    if not pp.is_file():return
    z=np.load(pp);g=fk(z['local'],prior['parents'],z['world_transform']);corners=tables[k].get('corners')
    if not corners:return
    for j,e in enumerate(row['windows']):
        if not target_id(e) or e.get('mode') in ('push','press') or e.get('vertex') is not None:continue
        out=HERE/'airborne'/v/k/str(j)
        if (out/'meta.json').is_file() and read(out/'meta.json')['worker']==sha(pp):continue
        tri,T=extract(k,j);a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));points=np.unique(tri.reshape(-1,3),axis=0);lo=(points@T[a:b,:3,:3].transpose(0,2,1))[:,:,2].min(1)+T[a:b,2,3];cut=max(np.median(np.array(corners)[:,2])+.005,lo[0]+.004)
        stretches=[(a+h,a+t+1) for h,t in spans(lo>cut,10)]
        if not stretches:continue
        l,r=max(stretches,key=lambda x:x[1]-x[0]);faces_hash=hashlib.sha256(np.round(tri,7).tobytes()).hexdigest();cache=HERE/'airborne_hulls'/(faces_hash+'.npz');cache.parent.mkdir(exist_ok=True)
        if not cache.exists():
            pieces=hulls(k,tri);np.savez_compressed(cache,**{'obj_'+str(i):v for i,v in enumerate(pieces)})
        model=dict(np.load(cache));model.update(T=T[l:r],b=np.array(0),e=np.array(r-l),mass=np.array(.05))
        # In a two-hand carry, export both actual hands to the same passive trial.
        sides={ee['side'][0].upper() for ee in row['windows'] if target_id(ee)==target_id(e) and ee.get('start',ee.get('begin'))<=l and ee.get('end_exclusive',ee.get('end'))>=r}
        for s in sides:
            sk=skins[s];P=np.stack([sk.points(G)*.001 for G in g[l:r]]);dom=sk.bones[sk.coeff[:,:,3].argmax(1)]
            for suff in ['Hand',*[d+str(h) for d in DIGITS for h in (1,2,3)]]:
                name=s+'_'+suff;cloud=P[:,dom==names.index(name)];pos=cloud.mean(1);dv=cloud-pos[:,None];ref=dv[len(dv)//2];U,_,Vt=np.linalg.svd(ref.T@dv);U[:,:,-1]*=np.linalg.det(U@Vt)[:,None]
                model['after_g_'+name]=ref[ConvexHull(ref).vertices];model['after_pos_'+name]=pos;model['after_rot_'+name]=(U@Vt).transpose(0,2,1)
        out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'probe.npz',**model);meta=dict(key=k,variant=v,worker=sha(pp),event=j,object=target_id(e),frames=[l,r],segment_seconds=(r-l)/30,source_triangles=len(tri),cad_sha=faces_hash,hulls=len([n for n in model if n.startswith('obj_')]),sides=sorted(sides),assumed_mass_kg=[.05,.15],geometry_source=specs[k]['input']['stage'])
        (out/'meta.json').write_text(json.dumps(meta));print(k,v,j,[l,r],meta['hulls'],flush=True)
def safe(job):
    try:build(*job)
    except Exception:(HERE/(job[0]+'-'+job[1]+'.air-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    jobs=[(k,v) for k in ['sort_the_rubbish_1l1r','sort_the_rubbish_2l2r','collect_the_shoes','organize_the_brushes','stack_the_boxes_right_left','stack_the_boxes_left_right','recovery_pick_objects_right_arm'] for v in (['overnight_load','overnight_supported'] if k=='collect_the_shoes' else ['overnight_finger_track'] if k=='organize_the_brushes' else ['overnight_compliant_carry','overnight_supported'])]
    # Distinct objects in a task share cached collision pieces across alternate poses.
    for job in jobs:safe(job)
