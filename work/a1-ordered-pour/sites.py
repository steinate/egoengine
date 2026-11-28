"""Track three sites per contacting skin patch, including palm and intermediate phalanges."""
import sys
jobs=sys.argv[1:]
from plan import *
from handle import unit
for k in jobs:
    c=context_for(k);d=folder/V/k;z=np.load(d/'worker.npz');gg=fk(z['local'],prior['parents'],z['world_transform']);sk=c['sk'];b,e=c['b'],c['e'];T=c['T'];tf=T[b];F=c['F'];p=sk.points(gg[b])*.001;q=(p-tf[:3,3])@tf[:3,:3];res=c['tree'].compute_closest_points(tensor(q),nthreads=1);cp=res['points'].numpy()@tf[:3,:3].T+tf[:3,3];nn=res['primitive_normals'].numpy()@tf[:3,:3].T;dist=np.linalg.norm(p-cp,axis=1);idx=np.searchsorted(F['z'],cp[:,2]).clip(0,len(F['z'])-1)
    if c['water']:rad=handle_surface(cp*1000,F)[2]
    else:rad=unit(cp[:,:2]-F['centers'][idx])
    dot=(nn[:,:2]*rad).sum(1);nn[dot<0]*=-1;keep=(abs(dot)>.50)&(cp[:,2]>F['z0']-.002)&(cp[:,2]<F['z1']+.002)&(dist<.0025)
    dom=sk.bones[sk.coeff[:,:,3].argmax(1)];groups=[c['palm'],*c['pads'],*[np.flatnonzero(dom==j) for j in c['js'][1:,1]]];bones=[c['wr'],*c['js'][:,-1],*c['js'][1:,1]];ctr=[];norm=[];digit=[];vid=[]
    # Fixed skin vertices throughout the hold avoid reassignment to a different material point.
    skin=np.stack([sk.points(g)*.001 for g in gg[b:e]])
    for j,(ids,bone) in enumerate(zip(groups,bones)):
        ids=ids[keep[ids]]
        if len(ids)<3:continue
        o=ids[np.argmin(dist[ids])];a=ids[np.linalg.norm(p[ids]-p[o],axis=1).argmax()];u=p[a]-p[o];h=ids[np.linalg.norm(np.cross(p[ids]-p[o],u),axis=1).argmax()]
        for i in np.unique([o,a,h]):
            n=(gg[b:e,bone,:3,:3]@(gg[b,bone,:3,:3].T@nn[i]));ctr.append(skin[:,i]+n*.005);norm.append(n);digit.append(j if j<6 else j-4);vid.append(int(i))
    out=dict(xyz=np.stack(ctr,1),norm=np.stack(norm,1),digit=digit,vertex=vid,worker_sha256=sha(d/'worker.npz'));np.savez_compressed(d/'sites.npz',**out);print(k,len(digit),flush=True)
