"""Locate the graspable solid directly from horizontal CAD sections in metres."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(sys.argv[1])/'a1-grasp-side/code'))
from targets import frames, np, out, read, write
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def rings(tri,z):
    a=tri.reshape(-1,3);b=np.roll(tri,-1,axis=1).reshape(-1,3);hit=(a[:,2]<z)!=(b[:,2]<z)
    aa=a[hit];bb=b[hit];xy=aa[:,:2]+(bb[:,:2]-aa[:,:2])*((z-aa[:,2])/(bb[:,2]-aa[:,2]))[:,None];xy=np.round(xy,5);P,I=np.unique(xy,axis=0,return_inverse=True)
    if not len(P):return []
    i=I[::2];j=I[1::2];n,lab=connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(len(P),len(P))),directed=False);result=[]
    for a in range(n):
        p=P[lab==a];lo=p.min(0);hi=p.max(0)
        if min(hi-lo)<.001:continue
        result.append(((lo+hi)/2,(hi-lo)/2,p))
    return sorted(result,key=lambda x:-np.prod(x[1]))
def inputs(k):
    s='R' if k.endswith('right_arm') else 'L';name='pot' if 'water' in k else 'liquors'
    return name,s,frames(k,name,s)
def report(k):
    name,s,(m,d,h,g,e,b,end,tri,T,_,u)=inputs(k)
    xyz=tri@T[b,:3,:3].T+T[b,:3,3];lo=xyz.min((0,1));hi=xyz.max((0,1));print(k,e,'bounds',lo,hi,'T',T[b],flush=True)
    for f in np.arange(.05,1,.05):
        z=lo[2]+f*(hi[2]-lo[2]);rs=rings(xyz,z)
        print(round(f,2),[(np.round((x-lo[:2])*1000).astype(int).tolist(),np.round(r*1000).astype(int).tolist()) for x,r,_ in rs[:10]])
if __name__=='__main__':
    for k in sys.argv[2:]:report(k)

def model(k,tri,T,b):
    """Fill each exterior contour independently so the handle opening stays empty."""
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import ConvexHull
    from PIL import Image,ImageDraw
    from targets import run
    f=run/'a1-pour-grip'/k/'feature.npz'
    if f.exists():return dict(np.load(f))
    xyz=tri@T[b,:3,:3].T+T[b,:3,3];low=xyz.min((0,1));high=xyz.max((0,1));H=high[2]-low[2];is_pot='water' in k
    a=low-.024;h=.00135;dims=np.ceil((high+.024-a)/h).astype(int)+1
    fill=np.zeros(dims[::-1],np.uint8);zmin=xyz[:,:,2].min(1);zmax=xyz[:,:,2].max(1)
    lower,upper=(.47,.745) if is_pot else (.655,.925)
    zref=low[2]+H*(lower+upper)/2
    ref=rings(xyz[(zmin<zref)&(zmax>=zref)],zref)
    x0=next(x for x,r,p in ref if np.linalg.norm(x-ref[0][0])>.055) if is_pot else ref[0][0]
    dirs=np.column_stack([np.cos(np.arange(80)*2*np.pi/80),np.sin(np.arange(80)*2*np.pi/80)])
    outline=[];zs=[];centres=[]
    for iz in range(dims[2]):
        z=a[2]+iz*h;subset=xyz[(zmin<z)&(zmax>=z)]
        if not len(subset):continue
        rr=rings(subset,z)
        image=Image.fromarray(fill[iz]);draw=ImageDraw.Draw(image)
        for x,r,p in rr:
            if len(p)<3 or np.linalg.matrix_rank(p-p[0],tol=.00002)<2:continue
            hull=ConvexHull(p);draw.polygon([tuple(y) for y in ((p[hull.vertices]-a[:2])/h).round().astype(int)],fill=1)
        fill[iz]=np.asarray(image)
        if low[2]+H*(lower-.017)<=z<=low[2]+H*(upper+.017):
            if not rr:continue
            # Outer boundary of the bar, or the outer (not inner) bottle ring.
            sel=min(rr,key=lambda row:np.linalg.norm(row[0]-x0)) if is_pot else rr[0]
            x,r,p=sel;centres.append(x);outline.append(((p-x)@dirs.T).max(0));zs.append(z)
    assert len(zs)>25
    signed=(distance_transform_edt(~fill.astype(bool))-distance_transform_edt(fill))*h
    data=dict(grid=signed.astype('f'),lo=a,hi=a+(dims-1)*h,dirs=dirs,profile=np.asarray(outline),z=np.asarray(zs),centers=np.asarray(centres),z0=low[2]+H*lower,z1=low[2]+H*upper,center=np.r_[x0,zref])
    f.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(f,**data);return data
