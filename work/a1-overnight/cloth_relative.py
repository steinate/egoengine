"""Measure hand acceleration relative to the actual tracked cloth vertex or selected seam."""
from qualification import *
from cloth_frame import patch_frames
from concurrent.futures import ProcessPoolExecutor

def audit(k):
    row=specs[k]
    stage=Usd.Stage.Open(read(Path(row['input']['layout'])/'fit.json')['source'])
    mesh=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'))
    cached={}
    for fn in (HERE/'scores').glob('*/'+k+'.json'):
        variant=fn.parent.name
        worker=worker_path(k,variant)
        config=worker.with_name('config.json')
        cfg=read(config) if config.is_file() else {}
        signature=sha(worker)
        out=HERE/'cloth_relative'/variant/(k+'.json')
        if out.is_file():
            previous=read(out)
            if previous.get('worker')==signature and previous.get('schema')==2:continue
        z=np.load(worker)
        world=fk(z['local'],prior['parents'],z['world_transform'])
        windows=cfg.get('selected_windows',row['windows'])
        edges={e['event']:e['vertices'] for e in cfg.get('events',[]) if isinstance(e,dict) and 'vertices' in e and 'event' in e}
        result=[]
        for j,e in enumerate(windows):
            a,b=e['begin'],e['end']
            vertex=e['vertex']
            edge=tuple(edges.get(j,()))
            key=(a,vertex,edge,z['source_frame'].tobytes())
            if key not in cached:
                T,_=patch_frames(mesh,vertex,z['source_frame'],a)
                if edge:
                    assert edge[0]==vertex
                    T[:,:3,3]=[np.asarray(mesh.GetPointsAttr().Get(int(f)+1))[list(edge)].mean(0) for f in z['source_frame']]
                cached[key]=T
            T=cached[key][a:b]
            p=world[a:b,names.index(e['side'][0].upper()+'_Hand'),:3,3]
            rel=((p-T[:,:3,3])[:,None]@T[:,:3,:3])[:,0]
            acc=np.linalg.norm(np.diff(rel,n=2,axis=0),axis=1)*1000
            result.append(dict(event=j,source_vertex=vertex,seam=edge,relative_accel_p99=float(np.quantile(acc,.99)),max_mm=float(acc.max())))
        out.parent.mkdir(parents=True,exist_ok=True)
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(schema=2,worker=signature,method='Native two-ring Kabsch frame; selected edge midpoint or original vertex',events=result)))
        tmp.replace(out)

if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(audit,[k for k in plan if k.startswith('fold_')]))
