"""Geometry in millimetres in the acquisition frame, independent of the camera and pouring angle."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path[:0]=[str(RUN/p) for p in ['a1-handle-wrap','a1-all-grasps','a1-conveyor-grip','a1-slender-grip']]
from bake import *
from handle import surface as handle_surface
from geometry import pad_geometry
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
KEYS=['pour_'+obj+'_'+side+'_arm' for obj in ['water','Baijiu','redwine'] for side in ['right','left']]
def context_for(k):
    ev=specs[k]['windows'][0];s=ev['side'];b,e=ev['start'],ev['end_exclusive'];water='water' in k
    fname=folder/'released'/k/'config.json'
    source=Path(specs[k]['input']['worker'])
    if water:source=folder/('handle_contour' if s=='L' else 'handle_settle')/k/'worker.npz'
    z=dict(np.load(source));g=fk(z['local'],prior['parents'],z['world_transform']);wr=names.index(s+'_Hand');js=np.array([[names.index(s+'_'+j+str(i)) for i in [1,2,3]] for j in DIGITS])
    sk=skins[s];palm,pads,area=pad_geometry(prior,sk,RUN/'a1-slender-grip'/('skin-'+s+'.npz'),s);d=RUN/'a1-hoi-quality'/k/'objects'/ev['object'];T=np.load(d/'field.npz')['T'];O=T@np.linalg.inv(T[b]);tri=np.load(d/'tri.npz')['tri'];world=tri@T[b,:3,:3].T+T[b,:3,3];xyz=world.reshape(-1,3);lo=xyz.min(0);hi=xyz.max(0);tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
    if water or 'Baijiu' in k:
        F=dict(np.load(RUN/'a1-pour-grip'/k/'feature.npz'))
        if water:F.update(dict(np.load(RUN/'a1-handle-wrap'/k/'native.npz')))
    else:
        # The decanter has circular sections. Intersect its actual wall triangles,
        # choosing the exterior ring rather than the interior of the hollow vessel.
        zz=np.linspace(lo[2]+.0002,hi[2]-.0002,320);cent=[];radii=[]
        for v in zz:
            mask=(world[:,:,2].min(1)<=v)&(world[:,:,2].max(1)>v);sub=world[mask];a=sub.reshape(-1,3);bb=np.roll(sub,-1,axis=1).reshape(-1,3);h=(a[:,2]<=v)!=(bb[:,2]<=v);a=a[h];bb=bb[h];p=a[:,:2]+(bb[:,:2]-a[:,:2])*((v-a[:,2])/(bb[:,2]-a[:,2]))[:,None];cn=(p.max(0)+p.min(0))/2;cent.append(cn);radii.append(np.linalg.norm(p-cn,axis=1).max())
        F=dict(z=zz,centers=np.array(cent),r=np.array(radii),z0=lo[2]+.49*(hi[2]-lo[2]),z1=lo[2]+.79*(hi[2]-lo[2]))
    f=(b+e)//2;g0=g[f];p=(sk.points(g0)-O[f,:3,3]*1000)@O[f,:3,:3];hg=np.array([p[idx].mean(0)[2] for idx in pads[1:]])
    rootz=(np.linalg.inv(O[f])@g[f,js[1:,0]])[:,2,3]*1000
    sign=float(np.sign(rootz[0]-rootz[-1]) or 1);mid=1000*(F['z0']+F['z1'])/2;span=1000*(F['z1']-F['z0'])
    return locals()
def material(c,frame,pts):
    O=c['O'][frame];return (pts-O[:3,3]*1000)@O[:3,:3]
def summary(c,p):
    pads=c['pads'];z=np.array([p[a,2].mean() for a in pads[1:]]);dip=p[np.concatenate(c['sk'].digit)]
    y=c['sign']*(z[:-1]-z[1:]);return dict(heights_mm=(z-c['mid']).round(2).tolist(),spacing_mm=y.round(2).tolist(),centre_mm=round(float(z.mean()-c['mid']),2),span_mm=round(float(c['span']),2))
if __name__=='__main__':
    for k in KEYS:
        c=context_for(k);print(k,summary(c,c['p']),flush=True)
