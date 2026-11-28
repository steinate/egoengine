"""Identify native Worker hand edges crossing the entire recorded garment, including palm and non-working fingers."""
from qualification import *
from concurrent.futures import ProcessPoolExecutor
def audit(k):
    # The USD stage owns this prim and must stay alive for the complete validation.
    stage=Usd.Stage.Open(read(Path(specs[k]['input']['layout'])/'fit.json')['source']);me=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'))
    tri=np.asarray(me.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);pts=me.GetPointsAttr();variants={};frames=None
    for f in (HERE/'scores').glob('*/'+k+'.json'):
        v=f.parent.name;src=worker_path(k,v);sig=sha(src);out=HERE/'cloth_witness'/v/(k+'.json')
        if out.exists() and read(out).get('worker')==sig:continue
        if sig in variants:variants[sig]['versions'].append(v);continue
        z=np.load(src);gs=fk(z['local'],prior['parents'],z['world_transform']);sfr=z['source_frame'].copy()
        if frames is None:frames=sfr
        assert np.array_equal(frames,sfr)
        variants[sig]=dict(g=gs,versions=[v],events=[[] for e in specs[k]['windows']])
    if not variants:return
    edge={};digits={}
    for s,sk in skins.items():
        tr=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];ed=np.unique(np.sort(tr[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
        edge[s]=ed;part=np.full(len( sk.points(next(iter(variants.values()))['g'][0]) ),5)
        for i,ids in enumerate(sk.digit):part[ids]=i
        digits[s]=part[ed[:,0]]
    for f,sfr in enumerate(frames):
        active=[(j,e) for j,e in enumerate(specs[k]['windows']) if e['begin']<=f<e['end']]
        if not active:continue
        cloud=np.asarray(pts.Get(int(sfr)+1));scene=objtree(cloud,tri)
        for j,e in active:
            s=e['side'][0].upper();ed=edge[s]
            for data in variants.values():
                P=skins[s].points(data['g'][f])*.001;v=P[ed[:,1]]-P[ed[:,0]];h=scene.cast_rays(tensor(np.c_[P[ed[:,0]],v]),nthreads=1)['t_hit'].numpy()
                ok=(h>0)&(h<1);length=np.where(ok,np.minimum(h,1-h),0)*np.linalg.norm(v,axis=1)*1000
                if length.max()>.65:
                    ix=np.flatnonzero(length>.65);data['events'][j].append(dict(frame=int(f),edges=int(len(ix)),max_interior_edge_mm=round(float(length.max()),2),parts=np.bincount(digits[s][ix],minlength=6).tolist()))
    for sig,data in variants.items():
        events=data['events']
        for v in data['versions']:
            out=HERE/'cloth_witness'/v/(k+'.json');out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(dict(key=k,variant=v,worker=sig,events=events,method='Entire native skinned triangle edge to complete garment triangle intersection, by thumb through little finger and palm, including only hits more than 0.65 mm inside a skin edge.')))
        print(k,data['versions'],[len(e) for e in events],flush=True)
def safe(k):
    try:audit(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:list(ex.map(safe,[k for k in plan if k.startswith('fold_')]))
