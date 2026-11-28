"""Transfer the right native pinch to the homologous left joints in the rest skeleton."""
from cloth_verify import *
def mirror():
 right=dict(np.load(ROOT/'pinch-R.npz'));rt=fk(rest[None],parents,np.eye(4))[0];Fr=np.diag([-1.,1,1]);sk,ids,pads,pose=geometry('L');ri=finger_bones('R');rw=jids('R')[-1];lw=jids('L')[-1]
 r0=tr(rt[rw,:3,:3])@rt[ri,:3,:3];l0=tr(rt[lw,:3,:3])@rt[ids,:3,:3]
 M=tr(l0)@Fr@r0;rot=M@(tr(rest[ri,:3,:3])@right['shape'])@tr(M)
 L=rest.copy();L[ids,:3,:3]=rest[ids,:3,:3]@rot
 # The anatomical curl and spread are signed relative to each hand.
 diag=read(dest/'fold_towels/analysis.json')
 p=right['support_parameters'];angles0=np.array([p[9:12],p[16:19],p[16:19]+[3,2,2],p[16:19]+[6,5,4]])
 Q=axisrot([0,0,-1],np.deg2rad(angles0));Q[:,0]=axisrot([1,0,0],np.deg2rad(p[12:16]))@Q[:,0];L[ids[1:],:3,:3]=rest[ids[1:],:3,:3]@Q
 b=np.linalg.inv(rt[lw])@rt
 for j in ids.ravel():b[j]=b[parents[j]]@L[j]
 v=sk.points(b);up=unit(np.array([[-.85,-.52,0],[-.94,-.28,-.12],[-.79,-.58,.16]]));p0,p1=pads[:2];ds=cdist(v[p0],v[p1]);dd=(v[p0]@up.T).mean(1)[:,None]+(v[p1]@up.T).mean(1)[None,:];i,j=np.unravel_index(np.where((ds<4.2)&(ds>1.6),dd+abs(ds-2.8),1e6).argmin(),ds.shape);sel=[p0[i],p1[j]];hit=hits_all(b[None],sk)[0];print('mirrored',hit,ds[i,j],ds.min(),((v-v[sel].mean(0))@up.T).min(0));p=p.copy();p[:9]=matrot(rot[0]).ravel()
 np.savez_compressed(ROOT/'mirror-L.npz',shape=L[ids,:3,:3],vertices=sel,parameters=p[:16],support_parameters=p,cross=hit,gap_mm=ds[i,j],direction=unit(v[sel[0]]-v[sel[1]]),local_mid=.001*v[sel].mean(0))
if __name__=='__main__':mirror()
