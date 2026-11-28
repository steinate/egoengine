"""Export a free kettle, a convex decomposition preserving the opening, and finger collision hulls."""
import sys
tasks=[x for x in sys.argv[1:] if x.startswith('pour_water')]
from bake import *
from scipy.spatial import ConvexHull
def hull(p):
    return p[ConvexHull(p).vertices]
def export(k):
    c=context(k);F=c['F'];sk=c['sk'];T=c['T'];b=c['b'];e=c['ev']['end_exclusive'];s=c['s'];w=c['wr'];d=folder/v/k;z=np.load(d/'worker.npz');gg=fk(z['local'],prior['parents'],z['world_transform'])[b:e]
    tri=np.load(c['d']/'tri.npz')['tri'];points=tri.reshape(-1,3)[::5]@T[b,:3,:3].T+T[b,:3,3];proj=(points[:,:2]-F['center'][:2])@c['inward']
    canonical=lambda p:(p-T[b,:3,3])@T[b,:3,:3]
    probe=dict(T=T[b:e],b=0,e=e-b,mass=.25,obj_body=hull(canonical(points[proj>.026])))
    # Local cells retain the hollow on the inner face. A convex hull around
    # an entire section would bridge the recess between the fingertips.
    section=F['section'];pitch=float(F['pitch']);origin=F['section_lo']
    for iz,levels in enumerate(np.array_split(np.arange(len(F['z'])),4)):
        levels=np.unique(np.r_[levels,max(0,levels[0]-1)])
        patches={}
        for j in levels:
            yy,xx=np.where(section[j]<=0)
            xy=np.c_[xx,yy]
            for cell in np.unique(xy//14,axis=0):
                inside=np.all((xy>=cell*14)&(xy<=cell*14+14),axis=1)
                q=xy[inside]*pitch+origin
                if len(q):patches.setdefault(tuple(cell),[]).append(np.c_[q,np.full(len(q),F['z'][j])])
        for (ix,iy),arrays in patches.items():
            pts=np.concatenate(arrays)
            if np.linalg.matrix_rank(pts-pts[0])==3:
                poly=hull(canonical(pts))
                if ConvexHull(poly).volume>1e-12:probe[f'obj_bar_{iz}_{ix}_{iy}']=poly
    # Reconstruct loaded skin rather than substituting MANO or a robot gripper.
    P=np.stack([sk.points(g)*.001 for g in gg]);groups=c['js'].ravel().tolist()+[w]
    for j in groups:
        bone=names[j];idx=np.flatnonzero(c['dom']==j)
        if j==w:idx=c['palm']
        pp=P[:,idx];cent=pp.mean(1);vs=pp-cent[:,None];base=vs[0];u,_,vh=np.linalg.svd(base.T@vs);u[:,:,-1]*=np.linalg.det(u@vh)[:,None]
        probe['after_g_'+bone]=hull(base);probe['after_pos_'+bone]=cent;probe['after_rot_'+bone]=(u@vh).transpose(0,2,1)
    np.savez_compressed(here/k/'probe.npz',**probe)
for k in tasks:export(k)
