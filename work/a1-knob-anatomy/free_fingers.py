"""Choose comfortable poses for the two unloaded fingers, rejecting mesh intersections."""
from fit import *
from audit import hits
import igl,trimesh
from itertools import product
from hashlib import sha256
def fix(s):
    k,src,z,a,ids=setup(s);dest=B/k;before=np.load(dest/'worker.npz');out=dict(before);x=out['local'];w=ids[2]
    cfg=json.loads((dest/'config.json').read_text())
    sk=Skin(A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),rig,s)
    reg=np.load(A/'a1-overnight/registered_scene'/k/'registration.npz');T=reg['T'];tri=reg['tri']
    mesh=trimesh.Trimesh(vertices=tri.reshape(-1,3),faces=np.arange(tri.size//3).reshape(-1,3),process=True);mesh.fix_normals(multibody=True)
    sign=1 if s=='R' else -1
    decisions={}
    for digit,di in [('Ring',3),('Pinky',4)]:
        inds=[names.index(s+'_'+digit+str(i)) for i in (1,2,3)]
        solved=False
        candidates=sorted(product([28,38,48,58,68],[32,45,58,70],[-12,-8,-4,0,4,8,12]),key=lambda v:((v[0]-38)/24)**2+((v[1]-48)/20)**2+(v[2]/13)**2)
        for m,p,spread in candidates:
            bend=np.array([m,p,.64*p]);pose=rest[inds,:3,:3]@axisrot([0.,0,1],sign*np.deg2rad(bend))
            pose[0]=rest[inds[0],:3,:3]@axisrot([1.,0,0],np.deg2rad(spread))@axisrot([0.,0,1],sign*np.deg2rad(m))
            base=x[a:a+1].copy();base[:,inds,:3,:3]=pose
            g=fk(base,parents,z['world_transform'])[0];P=sk.points(g)
            if any(hits(P[sk.faces[di]],P[sk.faces[j]]) for j in range(di)):continue
            vertices=(P[sk.digit[di]]*.001-T[a,:3,3])@T[a,:3,:3];d=igl.signed_distance(vertices,mesh.vertices,mesh.faces,igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)[0]
            if d.min()<.001:continue
            x[:,inds,:3,:3]=pose
            decisions[digit]=[m,p,.64*p,spread];solved=True;break
        if not solved:raise ValueError((s,digit,'no collision-free pose'))
    np.savez_compressed(dest/'worker.npz',**out)
    cfg['worker_sha256']=sha256((dest/'worker.npz').read_bytes()).hexdigest()
    cfg['unloaded_fingers_mcp_pip_dip_spread']=decisions;cfg['diagnostics']['after']=baseline(s,out,a,ids)
    (dest/'config.json').write_text(json.dumps(cfg,indent=2))
    print(s,decisions)
if __name__=='__main__':
    for s in os.environ.get('A1_HANDS','LR'):fix(s)
