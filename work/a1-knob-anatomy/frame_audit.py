"""Audit all frames on the skinned finger triangles and the closed registered knob mesh."""
import hashlib
import igl,trimesh
from fit import *
from audit import hits

def run(s):
    k,p,z,a,ids=setup(s);dest=B/k;new=dict(np.load(dest/'worker.npz'))
    sk=Skin(A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),rig,s)
    reg=np.load(A/'a1-overnight/registered_scene'/k/'registration.npz');tri=reg['tri'];T=reg['T']
    mesh=trimesh.Trimesh(vertices=tri.reshape(-1,3),faces=np.arange(tri.size//3).reshape(-1,3),process=True);mesh.fix_normals(multibody=True)
    assert mesh.is_watertight
    G=fk(new['local'],parents,new['world_transform'])
    frames=[]
    for f,g in enumerate(G):
        P=sk.points(g);V=(P*.001-T[f,:3,3])@T[f,:3,:3]
        d=1000*igl.signed_distance(V,mesh.vertices,mesh.faces,igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
        cross=[]
        for i in range(5):
            for j in range(i+1,5):
                if hits(P[sk.faces[i]],P[sk.faces[j]]):cross.append([i,j])
        frames.append(dict(frame=f,cross=cross,depth_mm=max(0.,-float(d.min())),pad_min_mm=[float(d[I].min()) for I in sk.tip]))
    depths=[r['depth_mm'] for r in frames]
    result=dict(worker_sha256=hashlib.sha256((dest/'worker.npz').read_bytes()).hexdigest(),frames=frames,
        cross_frames=[r['frame'] for r in frames if r['cross']],worst_frame=int(np.argmax(depths)),max_depth_mm=max(depths),
        thumb_index_contact_frames=sum(max(r['pad_min_mm'][:2])<=1.2 for r in frames[a:]),holding_frames=len(frames)-a)
    (dest/'frame-audit.json').write_text(json.dumps(result))
    print(s,{k:v for k,v in result.items() if k not in ['frames','worker_sha256']})
if __name__=='__main__':
    for s in os.environ.get('A1_HANDS','LR'):run(s)
