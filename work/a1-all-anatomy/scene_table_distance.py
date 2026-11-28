"""Exact table-component distance query in the server Open3D environment."""
import sys,json
from pathlib import Path
sys.path.insert(0,'/mnt/data/pengjiaqi/egoengine-workspace/run/env/python310')
import numpy as np
import open3d as o3


def main(table_path,points_path,output):
    table=Path(table_path);meta=json.loads(table.with_suffix('.json').read_text())
    tri=np.load(table)['triangles'];points=dict(np.load(points_path));offset=0
    results={k:np.full(len(v),np.inf) for k,v in points.items()};parts=[]
    for part in meta['prims']:
        t=tri[offset:offset+part['triangles']];offset+=part['triangles']
        mesh=o3.geometry.TriangleMesh(o3.utility.Vector3dVector(t.reshape(-1,3)),o3.utility.Vector3iVector(np.arange(t.size//3).reshape(-1,3)))
        mesh.merge_close_vertices(1e-7);mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles()
        closed=mesh.is_watertight()
        tree=o3.t.geometry.RaycastingScene(nthreads=2)
        tree.add_triangles(o3.t.geometry.TriangleMesh.from_legacy(mesh))
        for side,p in points.items():
            near=((p>=t.min((0,1))-.015)&(p<=t.max((0,1))+.015)).all(-1)
            f,i=np.nonzero(near)
            if len(f):
                q=o3.core.Tensor(np.ascontiguousarray(p[f,i],np.float32))
                values=(tree.compute_signed_distance(q,nthreads=2,nsamples=3) if closed else tree.compute_distance(q,nthreads=2)).numpy()
                np.minimum.at(results[side],f,values)
        parts.append(dict(prim=part['prim'],watertight=closed,triangles=len(mesh.triangles)))
    report=dict(scope='native hand and forearm vertices against actual rendered table components',table=meta,parts=parts,
                all_components_watertight=all(p['watertight'] for p in parts),sides={})
    for side,v in results.items():
        finite=np.isfinite(v)
        report['sides'][side]=dict(min_mm=float(v.min()*1000) if finite.any() else None,worst_frame=int(v.argmin()) if finite.any() else None,
            penetration_over_1mm_frames=np.flatnonzero(v<-.001).tolist(),
            signed_min_mm=[float(x*1000) if np.isfinite(x) else None for x in v])
    Path(output).write_text(json.dumps(report,indent=2,allow_nan=False));print({k:v for k,v in report.items() if k not in ['table','sides']},flush=True)


if __name__=='__main__':main(*sys.argv[1:])
