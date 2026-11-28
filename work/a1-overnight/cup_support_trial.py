"""Acquire the original seated cup before unloading it, with a finite tabletop and initial gravity."""
from cup_free_verify import *
from rollout_contact import reskin,rig
from rollout_grip import fk,prior,source

def case(job):
    v,j,mu,mass,control=job;k='organize_the_colorful_cups'
    p=ART/'airborne'/v/k/str(j)/'probe.npz';meta=json.loads(p.with_name('meta.json').read_text())
    inp=source(k,v,meta['worker']);z=dict(np.load(inp));m=ART/'cup_collision'/k
    cad=np.load(m/'material.npz');parts=m/'parts.npz';doc=json.loads((m/'geometry.json').read_text())
    assert sha_file(parts)==doc['parts_sha'] and doc['cad_sha']==meta['cad_sha']
    plan=json.loads((ART/'manifest.json').read_text())[k]['events'][j]['window'];s=meta['sides'][0]
    a=plan.get('begin',plan.get('start')); b=plan.get('end',plan.get('end_exclusive'));start=max(0,a-40);air,stop=meta['frames']
    end=min(len(z['local']),max(stop,b)+18);ts=slice(start,end);T=cad['T'+str(j)][ts]
    local=z['local'][ts];w=z['world_transform'];g=fk(local,prior['parents'],w if w.ndim==2 else w[ts])
    scene=dict(np.load(parts));scene.update(T=T,b=np.array(air-start),e=np.array(stop-start),table_corners=cad['corners'],mass=np.array(mass))
    template=[n for n in np.load(p).files if n.startswith('after_g_')]
    for name in template:scene[name]=None
    scene=reskin(scene,g,rig(s),s,((air+stop)//2)-start)
    if control:
        for n in scene:
            if n.startswith('after_pos_'):scene[n]=scene[n]+[3.,0.,0.]
    r=module.simulate(scene,mu=mu,stage='full')
    d=ART/'cup_acquisition'/v/k/str(j);d.mkdir(exist_ok=True,parents=True)
    receipt=dict(worker=meta['worker'],cad=doc['cad_sha'],collision=doc['parts_sha'],model_mass_kg=mass,friction=mu,hand_removed=control,first_frame=start,last_frame=end-1,carry=[air,stop],trial=r)
    (d/(str(mass)+'-'+str(mu)+'-'+str(control)+'.json')).write_text(json.dumps(receipt))
    print(s,mu,mass,control,r,flush=True)

def sha_file(p):return hashlib.sha256(p.read_bytes()).hexdigest()
if __name__=='__main__':
    v=sys.argv[1];jobs=[(v,j,mu,mass,off) for j in (0,1) for mass,mu,off in ((.05,.65,False),(.05,.45,False),(.15,.65,False),(.05,.65,True))]
    with ProcessPoolExecutor(3) as pool:list(pool.map(case,jobs))
