"""Build object-local signed distance fields from the episode geometry used to render each view."""
import json,sys,traceback
from pathlib import Path
here=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'--allow-root']
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
sys.path.insert(0,str(here.parent/'a1-overnight'))
from mesh_parts import extract, specs, np, objtree, tensor
for row in json.loads((here/'index.json').read_text()):
    k=row['key'];p=here/k;src=json.loads((p/row['recorded_view']/'source.json').read_text());spec=specs.get(k,{})
    if not spec:continue
    spec['input'].update(src)
    for j,e in enumerate(row['events']):
        obj=e.get('object') or e.get('link')
        if obj and (here.parent/'a1-hoi-quality'/k/'objects'/obj/'field.npz').exists():continue
        out=p/'surfaces'/f'{j}.npz';out.parent.mkdir(exist_ok=True)
        if out.exists():continue
        try:
            registered=Path(src['stage']).parent/'registration.npz'
            if e.get('vertex') is not None:
                from pxr import Usd,UsdGeom
                fit=json.loads((Path(src['layout'])/'fit.json').read_text())
                st=Usd.Stage.Open(fit['source']);mesh=UsdGeom.Mesh(st.GetPrimAtPath('/root/model/triangles'));triangles=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
                center=e['vertex'];ring=np.array([center])
                for _ in range(2):ring=np.unique(triangles[np.isin(triangles,ring).any(1)])
                faces=triangles[np.isin(triangles,ring).all(1)];idx=np.searchsorted(ring,faces)
                frames=np.load(src['worker'])['source_frame']
                patches=np.stack([np.asarray(mesh.GetPointsAttr().Get(int(f)+1))[ring] for f in frames])
                np.savez_compressed(out.with_name(str(j)+'.cloth.npz'),patch=patches,faces=idx,center=np.searchsorted(ring,center))
                continue
            if registered.exists() and 'tri' in np.load(registered).files:
                z=np.load(registered);tri=z['tri'];T=z['T']
            else:
                def ident(v):return (str(v['side'])[0].upper(),v.get('start',v.get('begin')),v.get('end_exclusive',v.get('end')))
                matches=[i for i,v in enumerate(spec['windows']) if ident(v)==ident(e)]
                if len(matches)!=1:raise ValueError('cannot match contact window')
                binding=spec['windows'][matches[0]]
                if not binding.get('object'):binding['object']=binding.get('link') or 'contact_link'
                tri,T=extract(k,matches[0])
            if len(T)!=row['frames']:raise ValueError('timeline mismatch')
            v=tri.reshape(-1,3);lo=v.min(0)-.012;hi=v.max(0)+.012
            shape=np.maximum(7,np.minimum(115,np.ceil((hi-lo)/.0025).astype(int)+1))
            axes=[np.linspace(i,j,n) for i,j,n in zip(lo,hi,shape)]
            g=np.stack(np.meshgrid(*axes,indexing='ij'),-1);tree=objtree(v,np.arange(len(v)).reshape(-1,3))
            sdf=tree.compute_signed_distance(tensor(g.reshape(-1,3)),nthreads=2,nsamples=3).numpy().reshape(tuple(shape))
            np.savez_compressed(out,lo=lo,hi=hi,dist=sdf.T,T=T)
        except Exception as exc:(p/'surfaces'/f'{j}.error').write_text(str(exc))
app.close()
