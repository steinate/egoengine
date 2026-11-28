"""Choose a temporally feasible sequence from locally adjacent contact IK solutions."""
from refit import *
from scene_contacts import field as voxel
from quality import table_distance
from opposition import opposed,supported
from scipy.ndimage import gaussian_filter1d
from joints import exp,logrot
from scipy.spatial.transform import Rotation
import itertools
def stitch(k,n,s,vers,dst):
 m,d0,h,G,e,b,end,tri,T,c,u=frames(k,n,s);vs=vers.split(',');base=out/vs[0]/'final'/k;d=dict(np.load(base/'worker.npz'));A=ArmSkin(Human(),s,d['local'],d['world_transform']);J=A.js;N=len(G);ids=np.arange(max(0,b-25),min(N,end+8));hold=(ids>=b)&(ids<end);I=len(ids);A0=A.basemat.clone();fit=read(Path(m['layout'])/'fit.json');W=A.ids[J[3]];data=[]
 for v in vs:
    p=out/v/'final'/k/'worker.npz'
    if p.is_file():data.append((v,np.load(p)['local'][:,J,:3,:3].copy()))
 variants=list(data)
 for (a,x),(cname,y) in itertools.combinations(data,2):
    r=logrot(x.transpose(0,1,3,2)@y)
    for alpha in [.25,.5,.75]:variants.append((a+'_'+cname+'_'+str(alpha),x@exp(r*alpha)))
 xyz=tri@T[b,:3,:3].T+T[b,:3,3];tt=tensor((T@np.linalg.inv(T[b]))[ids]);grid,lo,hi=voxel(xyz,out/(k+'-'+n+'-metric.npz'));geom=(tensor(grid)[None,None],tensor(lo),tensor(hi),tt);scene=o3.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(np.ascontiguousarray(xyz.reshape(-1,3),'f'),np.arange(xyz.size//3,dtype='uint32').reshape(-1,3))
 groups=[np.flatnonzero(np.isin(A.dom,J[4+3*z:7+3*z])) for z in range(5)];distals=np.flatnonzero(np.isin(A.dom,[J[6+j*3] for j in e.get('digits',range(5))]));cost=[];quats=[];pos=[];mids=[A.ids[h.idx(s+'_'+t+'1')] for t in ['Index','Mid','Ring','Pinky']];direct=tensor(u);ctr=tensor(c)
 for label,rot in variants:
    A.basemat[:,A.changed,:3,:3]=tensor(rot);P,H=A.vertices(ids);loc=(P-tt[:,None,:3,3])@tt[:,:3,:3];sd=sdf(P,geom).cpu().numpy();table=table_distance(P,fit).amin(1).cpu().numpy()*1000;p=loc.cpu().numpy();rr=scene.compute_closest_points(o3.core.Tensor(np.ascontiguousarray(p,'f')),nthreads=2);cp=rr['points'].numpy();nr=rr['primitive_normals'].numpy();nr[((cp-c)*nr).sum(-1)<0]*=-1;gap=np.linalg.norm(p-cp,axis=2)*1000;op=[]
    for i in range(I):
       regs=[]
       for gr in groups:
          cut=gr[(gap[i,gr]<3.5)&(sd[i,gr]>-.0035)]
          regs.append(supported(cp[i,cut],nr[i,cut],.015))
       op.append(opposed(regs))
    op=np.array(op);dep=np.maximum(0,-sd.min(1)*1000);di=gap[:,distals].min(1);w=H[:,W,:3,3];pa=.45*w+.55*H[:,mids,:3,3].mean(1);own=((pa-ctr)*direct).sum(1).cpu().numpy()*1000;side=((w-ctr)*direct).sum(1).cpu().numpy()*1000
    z=(~op)*hold*120+np.maximum(dep-2.95,0)**2*40+np.maximum(-table-.5,0)**2*30+np.maximum(di-4,0)**2*hold*6+((np.maximum(12-own,0)+np.maximum(6-side,0))**2)*(abs(ids-b)<10)
    cost.append(z);pos.append(w.cpu().numpy());R=np.concatenate([rot[ids],H[:,W,None,:3,:3].cpu().numpy()],1);quats.append(Rotation.from_matrix(R.reshape(-1,3,3)).as_quat().reshape(I,-1,4))
    print(label,int(sum(op&hold)),round(float(max(dep)),1),flush=True)
 C=np.stack(cost,1);R=np.asarray(quats).transpose(1,0,2,3);ps=np.stack(pos,1);K=len(variants);caps=np.r_[h.cap[J,1],7];half=np.r_[h.cap[J,2],72];ii=np.arange(K);bias=np.r_[0,np.ones(K-1)*.005]
 history=np.tile(ii[:,None],(1,15));val=C[0]+np.r_[0,np.ones(K-1)*1e4];prev=np.zeros((I,K),int)
 for i in range(1,I):
    dot=np.abs(np.einsum('ajc,bjc->abj',R[i-1],R[i]));ang=np.rad2deg(2*np.arccos(np.clip(dot,-1,1)));dist=np.linalg.norm(ps[i-1,:,None]-ps[i,None,:],axis=2)*1e3;cost1=150*np.maximum(ang-caps*.99,0).max(2)**2+.025*(ang**2).mean(2)+.13*np.maximum(dist-12,0)**2
    if i>=15:
       aa=R[i-15,history[:,0]];dot=np.abs(np.einsum('ajc,bjc->abj',aa,R[i]));ang=np.rad2deg(2*np.arccos(np.clip(dot,-1,1)));cost1+=120*np.maximum(ang-half*.99,0).max(2)**2
    mat=val[:,None]+cost1+1.4*(ii[:,None]!=ii);prev[i]=mat.argmin(0);history=np.c_[history[prev[i],1:],ii];val=mat.min(0)+C[i]+bias
 path=np.empty(I,int);path[-1]=0
 for i in range(I-1,0,-1):path[i-1]=prev[i,path[i]]
 L=d['local'];rot=np.stack([v[1][ids] for v in variants],1)[np.arange(I),path];L[ids[:,None],np.asarray(J)[None,:],:3,:3]=rot;dr=out/dst/'final'/k;dr.mkdir(parents=True,exist_ok=True);np.savez_compressed(dr/'worker.npz',**d);write(dr/'source.json',read(base/'source.json'))
if __name__=='__main__':
 with torch.no_grad():stitch(*sys.argv[2:7])
