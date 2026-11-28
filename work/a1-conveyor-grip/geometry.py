"""Object-fixed exposed-edge targets, and anatomical pad masks on native Worker skin."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull,cKDTree
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'a1-slender-grip'))
from audit import Skin,fk,field_data

def unit(x):
    return x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))

def pad_geometry(h,sk,skinpath,side):
    z=np.load(skinpath);tri=z['tri']
    base=h['rest'].copy();g=fk(base[None],h['parents'],np.eye(4))[0];v=sk.points(g)
    digit=lambda n:sk.names.index(side+'_'+n)
    # Curl all proximal finger joints about the native flexion axes to identify the palm side.
    bent=base.copy()
    for name in ('Index','Mid','Ring','Pinky'):
        j=digit(name+'1');bent[j,:3,:3]=base[j,:3,:3]@Rotation.from_rotvec([0,0,.15*(1 if side=='R' else -1)]).as_matrix()
    vg=sk.points(fk(bent[None],h['parents'],np.eye(4))[0])
    normal=unit(np.mean([np.mean(vg[t]-v[t],axis=0) for t in sk.tip[1:]],axis=0))
    wrist=g[digit('Hand'),:3,3]*1000;knuckles=np.array([g[digit(n+'1'),:3,3]*1000 for n in ('Index','Mid','Ring','Pinky')])
    forward=unit(knuckles.mean(0)-wrist);span=np.mean(np.linalg.norm(knuckles-wrist,axis=1))
    ti=v[tri];cross=np.cross(ti[:,1]-ti[:,0],ti[:,2]-ti[:,0]);area=np.linalg.norm(cross,axis=1)/2
    nv=np.zeros_like(v)
    for j in range(3):np.add.at(nv,tri[:,j],cross)
    nv=unit(nv);at=v-wrist
    dom=z['ids'][np.arange(len(v)),z['weights'].argmax(1)]
    # Use the broad palmar surface from the heel to the metacarpals, excluding wrist and dorsum.
    forwardpos=at@forward/span
    eligible=(dom==digit('Hand'))&(forwardpos>.20)&(forwardpos<1.12)
    orient=1 if np.mean((at[eligible]@normal-np.median(at[eligible]@normal))*(nv[eligible]@normal))>0 else -1
    palm=np.where(eligible & ((nv@normal)*orient>.2))[0]
    pad=[]
    for i,ids in enumerate(sk.tip):
        center=v[ids].mean(0)
        if i==0:
            toward=unit(v[sk.tip[1]].mean(0)-center)
        else:toward=normal
        ii=ids[((v[ids]-center)@toward)>np.percentile((v[ids]-center)@toward,35)]
        pad.append(ii)
    a=np.zeros(len(v))
    for j in range(3):np.add.at(a,tri[:,j],area/3)
    return palm,pad,a

def make_edge(objects,row,g,sk,palm,pads):
    obj=row['object'];folder=objects/obj;T,sd=field_data(folder/'field.npz');b,e=row['start'],row['end_exclusive']
    tri=np.load(folder/'tri.npz')['tri']*1000
    pts=np.unique(tri.reshape(-1,3),axis=0);basis=np.linalg.svd(np.cov(pts.T))[0];normal=basis[:,2].copy()
    t=T[b];w=sk.points(g[b]);w=(w-t[:3,3]*1000)@t[:3,:3];center=pts.mean(0);xy=(pts-center)@basis[:,:2];hull=ConvexHull(xy)
    v=xy[hull.vertices];q1=v;q2=np.roll(v,-1,axis=0);norms=unit(np.stack([(q2-q1)[:,1],-(q2-q1)[:,0]],axis=1))
    # Sample an even distance along the exposed outline, avoiding a bias toward high tessellation.
    length=np.linalg.norm(q2-q1,axis=1);dist=np.arange(0,length.sum(),2.5);ix=np.searchsorted(length.cumsum(),dist,side='right')
    rim=q1[ix]+(q2-q1)[ix]*((dist-np.r_[0,length.cumsum()][ix])/length[ix])[:,None]
    palmxy=(w[palm].mean(0)-center)@basis[:,:2];tipxy=(w[pads[0]].mean(0)-center)@basis[:,:2]
    reach=(w[palm].mean(0)-center)@basis[:,:2];reach=unit(reach)
    world=(rim@basis[:,:2].T+center)@t[:3,:3].T+t[:3,3]*1000
    score=np.linalg.norm(rim-tipxy,axis=1)+.45*np.linalg.norm(rim-palmxy,axis=1)-22*(norms[ix]@reach)
    if 'package' not in obj:score-=.65*(world[:,2]-np.median(world[:,2]))
    support=row.get('support')
    if support:
        st,ss=field_data(objects/support/'field.npz');gap=ss((world-st[b,:3,3]*1000)@st[b,:3,:3]);score+=2*np.maximum(0,20-gap)
    pick=score.argmin();out=norms[ix[pick]]@basis[:,:2].T;point=rim[pick]@basis[:,:2].T+center
    # Smooth the outline normal across mesh facets at the selected edge.
    near=np.linalg.norm(rim-rim[pick],axis=1)<16;out=unit(norms[ix[near]].mean(0)@basis[:,:2].T)
    if (w[pads[0]].mean(0)-np.mean([w[i].mean(0) for i in pads[1:3]],axis=0))@normal<0:normal=-normal
    tangent=unit(np.cross(normal,out))
    if (w[pads[2]].mean(0)-w[pads[1]].mean(0))@tangent<0:tangent=-tangent
    return point,out,tangent,normal,basis,center,hull

def face_at(field,projection,n,sign):
    _,sd=field_data(field);line=np.arange(-100.,101.,.3);values=sd(projection+line[:,None]*n)
    ix=np.where(values<0)[0]
    if len(ix):
        i=ix[-1] if sign>0 else ix[0];j=i+sign
        offset=line[i]-values[i]*(line[j]-line[i])/(values[j]-values[i])
    else:offset=line[np.abs(values).argmin()]
    return projection+(offset+sign*.35)*n
