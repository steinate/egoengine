"""Select actual Worker fingertip vertices and opposing target mesh patches, in millimetres."""
import numpy as np
from scipy.spatial import cKDTree
from audit import field_data

def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(.00001)

def correspondences(field,poses,skin,wide):
    tri=np.load(field.with_name('tri.npz'))['tri'].astype(float)*1000
    rng=np.random.default_rng(813)
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    faces=tri[rng.choice(len(area),size=48000,p=area/area.sum())]
    uv=rng.random((len(faces),2));uv=np.where(uv.sum(1)[:,None]>1,1-uv,uv)
    cloud=faces[:,0]+(faces[:,1]-faces[:,0])*uv[:,:1]+(faces[:,2]-faces[:,0])*uv[:,1:]
    _,i=np.unique(np.round(cloud/1.35),axis=0,return_index=True);cloud=cloud[i]
    _,sd=field_data(field)
    normals=unit(np.stack([sd(cloud+d)-sd(cloud-d) for d in np.eye(3)*.7],1))
    # Snap the sampled mesh to the zero isosurface used for independent verification.
    cloud=cloud-normals*sd(cloud)[:,None]
    tree=cKDTree(cloud)
    selected=[];anchors=[]
    for x in poses:
        groups=[]
        for ids in skin.tip[:3]:
            p=x[ids];neighbors=np.unique(tree.query(p,k=min(50,len(cloud)))[1])
            gap,vi=cKDTree(p).query(cloud[neighbors])
            order=gap.argsort()[:190];idx=neighbors[order]
            groups.append((cloud[idx],normals[idx],gap[order],ids[vi[order]]))
        a,na,ga,ia=groups[0];best=None
        for j,(b,nb,gb,ib) in enumerate(groups[1:]):
            u=b[None]-a[:,None];width=np.linalg.norm(u,axis=2);u/=width[:,:,None].clip(.01)
            cost=ga[:,None]+gb[None]+.05*width+1*j
            cost+=250*np.maximum(0,na@nb.T+.67)**2
            cost+=200*np.maximum(0,(u*na[:,None]).sum(2)+.55)**2
            cost+=200*np.maximum(0,.55-(u*nb[None]).sum(2))**2
            cost+=5*(np.maximum(0,width-(69 if wide else 36))+np.maximum(0,3-width))
            i,k=np.unravel_index(cost.argmin(),cost.shape)
            if best is None or cost[i,k]<best[0]:
                best=(cost[i,k],[ia[i],ib[k]],[a[i]+na[i]*.25,b[k]+nb[k]*.25])
        selected.append(best[1]);anchors.append(best[2])
    return np.asarray(selected),np.asarray(anchors)/1000
