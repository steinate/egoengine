"""Export a free kettle, a convex decomposition preserving the opening, and finger collision hulls."""
import sys
tasks=[x for x in sys.argv[1:] if x.startswith('pour_')]
from model import *
from plan import V
from scipy.spatial import ConvexHull
def hull(p):
    return p[ConvexHull(p).vertices]
def export(k):
    c=context_for(k);F=c['F'];sk=c['sk'];T=c['T'];b=c['b'];e=c['ev']['end_exclusive'];s=c['s'];w=c['wr'];d=folder/V/k;z=np.load(d/'worker.npz');gg=fk(z['local'],prior['parents'],z['world_transform'])[b:e]
    tri=c['world'];points=tri.reshape(-1,3)[::5]
    canonical=lambda p:(p-T[b,:3,3])@T[b,:3,:3]
    probe=dict(T=T[b:e],b=0,e=e-b,mass=.25,worker_sha256=sha(d/'worker.npz'))
    if not c['water']:
        # Layered exterior collision volumes match the convex neck taper and shoulder.
        # All contacts are outside the neck below the mouth.
        edges=np.linspace(c['lo'][2],c['hi'][2],25)
        for i,(bottom,top) in enumerate(zip(edges,edges[1:])):
            solids=[]
            for h in (bottom+.00001,(bottom+top)/2,top-.00001):
                subset=tri[(tri[:,:,2].min(1)<h)&(tri[:,:,2].max(1)>=h)];a=subset.reshape(-1,3);bb=np.roll(subset,-1,axis=1).reshape(-1,3);mask=(a[:,2]<h)!=(bb[:,2]<h);a=a[mask];bb=bb[mask]
                if len(a):solids.append(a+(bb-a)*((h-a[:,2])/(bb[:,2]-a[:,2]))[:,None])
            if len(solids)>=2:probe['obj_section_'+str(i)]=hull(canonical(np.concatenate(solids)))
    else:
        inward=unit(np.median(points[:,:2],axis=0)-F['center'][:2]);proj=(points[:,:2]-F['center'][:2])@inward
        probe['obj_body']=hull(canonical(points[proj>.026]))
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
        bone=names[j];idx=np.flatnonzero(sk.bones[sk.coeff[:,:,3].argmax(1)]==j)
        if j==w:idx=c['palm']
        pp=P[:,idx];cent=pp.mean(1);vs=pp-cent[:,None];base=vs[0];u,_,vh=np.linalg.svd(base.T@vs);u[:,:,-1]*=np.linalg.det(u@vh)[:,None]
        probe['after_g_'+bone]=hull(base);probe['after_pos_'+bone]=cent;probe['after_rot_'+bone]=(u@vh).transpose(0,2,1)
    np.savez_compressed(d/'probe.npz',**probe)
for k in tasks:export(k)
