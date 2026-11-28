"""Release real archived airborne sections with the chosen Worker animation and an identical no-hand control."""
from refine import *
from scipy.spatial import ConvexHull
import importlib.util
physics_path=here.parent/'a1-basic-review/quality/dynamic_passive.py'
spec=importlib.util.spec_from_file_location('native_load_trial',physics_path);physics=importlib.util.module_from_spec(spec);spec.loader.exec_module(physics)
old_archive=A/'a1-overnight'
def run_one(item):
    k,items=item;p=dest/k;r=read(p/'task.json');fs=sources(r);c=read(p/'analysis.json');z=np.load(p/'worker.npz');g=fk(z['local'],parents,z['world_transform']);results=[]
    for j,probes in sorted(items.items()):
        sample=None
        for probe in probes:
            m=read(probe.with_name('meta.json'));l,h=m['frames'];f=fs.get(j)
            if not isinstance(f,Field) or not (0<=l<h<=len(g)) or m['object']!=(r['events'][j].get('object') or r['events'][j].get('link')):continue
            archive=np.load(probe);T=archive['T']
            if len(T)!=h-l or not np.allclose(T,f.T[l:h],atol=.0002):continue
            sample=m,l,h,T,probe;break
        if sample is None:continue
        m,l,h,T,probe=sample;props=old_archive/'asset_mass'/(k+'.json');entry=read(props)['values'].get(m['object'],{}) if props.exists() else {}
        bodies=entry.get('bodies',[]);auth=len(bodies)==1 and bodies[0].get('mass_kg',0)>0
        mass=bodies[0]['mass_kg'] if auth else .05
        model={key:archive[key] for key in archive if key.startswith('obj_')}
        model.update(T=T,b=np.array(0),e=np.array(h-l),mass=np.array(mass),initial_object_twist=np.r_[(T[1,:3,3]-T[0,:3,3])*30,R.from_matrix(T[0,:3,:3].T@T[1,:3,:3]).as_rotvec()*30])
        for s in m['sides']:
            sk=skins[s];pts=whole_skin(g[l:h],sk);dom=sk.bones[sk.coeff[:,:,3].argmax(1)]
            for suff in ['Hand',*[d+str(x) for d in DIGITS for x in (1,2,3)]]:
                name=s+'_'+suff;cloud=pts[:,dom==names.index(name)];pos=cloud.mean(1);dv=cloud-pos[:,None];ref=dv[len(dv)//2];U,_,Vt=np.linalg.svd(ref.T@dv);U[:,:,-1]*=np.linalg.det(U@Vt)[:,None]
                model['after_g_'+name]=ref[ConvexHull(ref).vertices];model['after_pos_'+name]=pos;model['after_rot_'+name]=tr(U@Vt)
        result=physics.simulate(model,mu=.65,stage='hold');ctrl=physics.simulate({key:(v+[3.,0,0] if key.startswith('after_pos_') else v) for key,v in model.items()},mu=.65,stage='hold')
        results.append(dict(event=j,start=l,end=h,object=m['object'],mass_kg=mass,mass_from_asset=auth,friction=.65,contacts=result,no_hand=ctrl,asset_sha=m['cad_sha']))
    if results:(p/'free-load.json').write_text(json.dumps(dict(worker_sha256=c['worker_sha256'],engine='MuJoCo '+physics.mj.__version__,events=results)))
    return k,len(results),sum(e['contacts']['passed'] and not e['no_hand']['passed'] for e in results)
if __name__=='__main__':
    index={r['key']:r for r in read(dest/'index.json')};rows={}
    for p in old_archive.glob('airborne/*/*/*/probe.npz'):
        k=p.parents[1].name;j=int(p.parent.name)
        if k in index and j<len(index[k]['events']):rows.setdefault(k,{}).setdefault(j,[]).append(p)
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(4) as pool:
        for f in as_completed([pool.submit(run_one,item) for item in rows.items()]):
            try:print(f.result(),flush=True)
            except Exception:traceback.print_exc()
