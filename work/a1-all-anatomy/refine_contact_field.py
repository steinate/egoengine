"""Build a local high-resolution contact field from the original scene mesh.

The region is selected from an elongated source collider component, never a
world-space hand waypoint. The original coarse field remains the outside-ROI
collision source. This utility changes no asset, object pose or camera.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import open3d as o3d


def main(request_path):
    request=json.loads(Path(request_path).read_text())
    field_path=Path(request['field']);tri_path=Path(request['tri']);out=Path(request['output'])
    assert hashlib.sha256(field_path.read_bytes()).hexdigest()==request['base_field_sha256']
    raw=np.load(field_path);tri=np.load(tri_path)['tri'].astype(np.float32)
    mesh=o3d.t.geometry.TriangleMesh(o3d.core.Tensor(tri.reshape(-1,3)),
             o3d.core.Tensor(np.arange(tri.size//3,dtype=np.uint32).reshape(-1,3)))
    scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(mesh)
    lo=np.asarray(request['lo']);hi=np.asarray(request['hi']);spacing=float(request['spacing_m'])
    shape=np.ceil((hi-lo)/spacing).astype(int)+1
    assert np.prod(shape)<18_000_000,shape
    step=(hi-lo)/(shape-1);count=int(np.prod(shape));distance=np.empty(count,np.float32)
    for start in range(0,count,100000):
        indices=np.array(np.unravel_index(np.arange(start,min(start+100000,count)),shape)).T
        points=(lo+indices*step).astype(np.float32)
        distance[start:start+len(points)]=scene.compute_signed_distance(o3d.core.Tensor(points),nthreads=8,nsamples=3).numpy()
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'fine-field.npz',dist=distance.reshape(shape).T,lo=lo,hi=hi,T=raw['T'])
    info=dict(**request,shape=shape.tolist(),actual_spacing_m=step.tolist(),
              original_tri_sha256=hashlib.sha256(tri_path.read_bytes()).hexdigest(),
              original_object_transform_sha256=hashlib.sha256(raw['T'].tobytes()).hexdigest(),
              field_sha256=hashlib.sha256((out/'fine-field.npz').read_bytes()).hexdigest(),
              query_backend='Open3D 0.19 RaycastingScene, original full mesh, 3 signed-distance samples',
              scope='contact-region precision; not proof that the input mesh is watertight')
    (out/'fine-field.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)


if __name__=='__main__':main(sys.argv[1])
