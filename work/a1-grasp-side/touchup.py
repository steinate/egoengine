"""Repair failed frames using exact native-skin checks on coherent local pose corrections."""
from refit import *
from quality import table_distance
from scene_contacts import field as voxel
from opposition import supported,opposed
from scipy.ndimage import gaussian_filter1d
from joints import logrot,exp
def improve(k,n,s,ver,dst):
 m,d0,h,G,e,b,end,tri,T,c,u=frames(k,n,s);srcf=out/ver/'final'/k;d=dict(np.load(srcf/'worker.npz'));A=ArmSkin(Human(),s,d['local'],d['world_transform']);J=A.js;N=len(G);old=A.body[:,J,:3,:3];nat=A.rotations;params=A.params();el=euler(A.rest[2].cpu().numpy().T@d['local'][:,J[2],:3,:3],'XYZ');params[:,5]=tensor(el[:,0]);q0=torch.cat([params,tensor(el[:,1:2])],1)
 def raw(x):
    o=nat(x[:,:26]);v=torch.zeros_like(x[:,:3]);v[:,1]=x[:,26];r=o.clone();r[:,2]=o[:,2]@rotation(v);return r
 fix=old@raw(q0).transpose(-1,-2);q=q0.clone();tt=tensor(T@np.linalg.inv(T[b]));xyz=tri@T[b,:3,:3].T+T[b,:3,3];grid,low,high=voxel(xyz,out/(k+'-'+n+'-metric.npz'));dg=tensor(grid)[None,None];low=tensor(low);high=tensor(high);groups=[np.flatnonzero(np.isin(A.dom,J[4+i*3:7+i*3])) for i in range(5)];digits=np.flatnonzero(np.isin(A.dom,[J[6+3*j] for j in e.get('digits',range(5))]));fit=read(Path(m['layout'])/'fit.json');sc=o3.t.geometry.RaycastingScene(nthreads=3);sc.add_triangles(np.ascontiguousarray(xyz.reshape(-1,3),'f'),np.arange(xyz.size//3,dtype='uint32').reshape(-1,3))
 lo=tensor(np.r_[[-10,-24],[-155]*3,3,-45,-21,-41,[-55,-69,-55,-3,-3],np.tile([-20,-4,-3],4),-81]*D);hi=tensor(np.r_[[38,24],[155]*3,143,45,21,41,[55,69,82,100,82],np.tile([20,94,100],4),81]*D)
 def metrics(qv,ix):
    A.rotations=lambda x:fix[ix]@raw(x);P,_=A.vertices(ix,qv);M=tt[ix];sd=sdf(P,(dg,low,high,M)).cpu().numpy()*1000;floor=table_distance(P,fit).amin(1).cpu().numpy()*1000;loc=((P-M[:,None,:3,3])@M[:,:3,:3]).cpu().numpy();dep=np.maximum(0,-sd.min(1));out=np.zeros(len(ix));gapf=np.zeros(len(ix))
    res=sc.compute_closest_points(o3.core.Tensor(np.ascontiguousarray(loc,'f')),nthreads=3);cp=res['points'].numpy();nr=res['primitive_normals'].numpy();nr[((cp-c)*nr).sum(-1)<0]*=-1;gap=np.linalg.norm(loc-cp,axis=-1)*1000;gapf=gap[:,digits].min(1)
    for a,t in enumerate(ix):
       if not b<=t<end:continue
       regs=[]
       for gr in groups:
          cut=gr[(gap[a,gr]<3.35)&(sd[a,gr]>-3.35)];regs.append(supported(cp[a,cut],nr[a,cut],.015))
       out[a]=not opposed(regs)
    return out*70+np.maximum(0,dep-3.05)**2*38+np.maximum(0,-floor-.15)**2*35+np.maximum(0,gapf-4.9)**2*((ix>=b)&(ix<end))*2
 rng=np.random.default_rng(49812);ids=np.arange(b-20,end);cost=metrics(q[ids],ids);scale=np.array([.8,.8,.5,.5,.5,.7,1.7,1.7,2.1,3.4,4.,4.,5.,5.,3.,4.,4.,3.,4.,4.,3.,4.,4.,3.,4.,4.,1.3])*D
 attempts=np.zeros(len(ids));initial=cost.sum()
 for it in range(140):
    bad=np.where((cost>1)&(attempts<2))[0]
    if not len(bad):break
    # Repair a problematic frame and retain only corrections that improve the
    # surrounding sequence. A compact bell envelope preserves continuity.
    j=bad[np.argmax(np.minimum(cost[bad],110)*(1+rng.random(len(bad))*.45)/(1+attempts[bad]))];t=ids[j];attempts[j]+=1;trials=85
    off=rng.normal(size=(trials,27))*scale;mag=rng.choice([.5,1,1.8,2.6],trials);off*=mag[:,None];off[:trials//3,:9]=0;off[:trials//3,-1]=0;off[trials//3:trials//2,9:]=0;off[0]*=0
    amp=tensor(off);test=(q[t]+amp).clamp(lo,hi);one=np.repeat(t,trials);scores=metrics(test,one);rank=np.argsort(scores+np.mean((off/scale)**2,1)*.025)
    if scores[rank[0]]>=cost[j]-.2:continue
    # Re-evaluate the real trajectory, including neighboring passing frames.
    best=None;z0=max(0,j-9);z1=min(len(ids),j+10);zz=np.arange(z0,z1);ix=ids[zz];current=cost[zz].sum()
    for ixbest in rank[:4]:
       if scores[ixbest]>scores[rank[0]]+2:continue
       for sig in (2.4,4.1):
          fac=tensor(np.exp(-.5*((ix-t)/sig)**2))[:,None];candidate=(q[ix]+fac*(test[ixbest]-q[t])).clamp(lo,hi);new=metrics(candidate,ix);value=new.sum()+.015*np.mean((off[ixbest]/scale)**2)
          if value<current-.15 and (best is None or value<best[0]):best=(value,candidate,new)
    if best is not None:q[ix]=best[1];cost[zz]=best[2]
    if it%20==0:print(it,'cost',round(cost.sum(),1),'bad',int(sum(cost>1)),flush=True)
 A.rotations=lambda x:fix@raw(x);r=A.rotations(q).cpu().numpy();l=d['local'];l[:,J,:3,:3]=r;t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];scs,_=measure(h,l,t);ax=evaluate(h,l);bad={i for i,z in enumerate(scs) if (z>h.cap[i]+.035).any()}|{h.idx(z) for z,v in ax.items() if v['max_excess_deg']>.08};restore(h,l,s,bad);dest=out/dst/'final'/k;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**d);write(dest/'source.json',read(srcf/'source.json'));print('cost before, after',initial,cost.sum(),flush=True)
if __name__=='__main__':
 with torch.no_grad():improve(*sys.argv[2:7])
