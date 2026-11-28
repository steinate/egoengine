"""Reuse verified collision pieces only for identical CAD, with this episode's frames, table and native hand."""
from qualification import *
from scipy.spatial import ConvexHull

def prepare(k,v):
    left=k.replace('right_arm','left_arm')
    source=run/'a1-hoi-quality'/left/'physics/probe.npz'
    canonical=run/'a1-hoi-quality'/left/'objects'
    current=run/'a1-hoi-quality'/k/'objects'
    e=specs[k]['windows'][0]; s=e['side'][0].upper(); obj=e['object']
    others=[d.name for d in current.iterdir() if d.is_dir() and d.name!=obj]
    if len(others)!=1:raise ValueError('ambiguous fixture')
    fixture=others[0]
    for name in (obj,fixture):
        a=np.load(current/name/'tri.npz')['tri'];b=np.load(canonical/name/'tri.npz')['tri']
        if a.shape!=b.shape or not np.allclose(a,b,atol=1e-6,rtol=0):raise ValueError(name+' CAD differs, needs individual convex decomposition')
    with np.load(source) as probe:
        scene={key:probe[key] for key in probe if key.startswith(('obj_','rack_')) or key=='mass'}
    T=np.load(current/obj/'field.npz')['T']; F=np.load(current/fixture/'field.npz')['T']
    if abs(F-F[0]).max()>.005:raise ValueError('fixture motion unsupported')
    corners=np.asarray(tables[k]['corners']); a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
    scene.update(T=T,b=a,e=b,table_corners=corners,rack_T=F[0])
    src=worker_path(k,v);z=np.load(src);g=fk(z['local'],prior['parents'],z['world_transform']);assert len(T)==len(g)
    sk=skins[s];P=np.stack([sk.points(G)*.001 for G in g]);dominant=sk.bones[sk.coeff[:,:,3].argmax(1)]
    for suffix in ['Hand',*[n+str(i) for n in DIGITS for i in (1,2,3)]]:
        name=s+'_'+suffix; j=names.index(name);cloud=P[:,dominant==j];pos=cloud.mean(1);dv=cloud-pos[:,None];ref=dv[(a+b)//2]
        U,_,Vt=np.linalg.svd(ref.T@dv);U[:,:,-1]*=np.linalg.det(U@Vt)[:,None]
        scene['after_g_'+name]=ref[ConvexHull(ref).vertices];scene['after_pos_'+name]=pos;scene['after_rot_'+name]=(U@Vt).transpose(0,2,1)
    d=HERE/'passive'/v/k;d.mkdir(parents=True,exist_ok=True);np.savez_compressed(d/'probe.npz',**scene)
    (d/'meta.json').write_text(json.dumps(dict(key=k,variant=v,worker_sha256=sha(src),mechanism=None,canonical_probe_sha256=sha(source),active_side=s,table_source=specs[k]['input']['stage'],solver_sha256=sha(__file__))))
    print(k,v,flush=True)

if __name__=='__main__':
    for k,v in [('hang_the_cup_on_rack_right_arm','overnight_exterior'),('insert_the_markpen_in_penholder_right_arm','overnight_polish'),('insert_the_flower_in_vase_right_arm',plan['insert_the_flower_in_vase_right_arm']['variant'])]:
        try:prepare(k,v)
        except Exception:(HERE/(k+'.paired-error')).write_text(traceback.format_exc())
