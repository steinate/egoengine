from fit import *
import trimesh
from audit import hits

def check(s):
    k,p,z,a,ids=setup(s);reg=np.load(A/'a1-overnight/registered_scene'/k/'registration.npz');T=reg['T'];tri=reg['tri']
    mesh=trimesh.Trimesh(vertices=tri.reshape(-1,3),faces=np.arange(tri.size//3).reshape(-1,3),process=True);mesh.fix_normals(multibody=True)
    sk=Skin(A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),rig,s)
    for label,zz in [('before',z),('candidate',dict(np.load(B/k/'worker.npz')))]:
        g=fk(zz['local'],parents,zz['world_transform'])
        vertex=sk.points(g[a]);local=(vertex*.001-T[a,:3,3])@T[a,:3,:3]
        dist=-1000*trimesh.proximity.signed_distance(mesh,local)
        cross=[(i,j) for i in range(5) for j in range(i+1,5) if hits(vertex[sk.faces[i]],vertex[sk.faces[j]])]
        print(k,label,'welded/closed',mesh.is_watertight,'penetration',-dist.min(),'pad min/max abs nearest',[(round(dist[idx].min(),1),round(abs(dist[idx]).min(),1)) for idx in sk.tip],'finger inters',cross,flush=True)
if __name__=='__main__':
    for s in 'LR':check(s)
