"""Transport neighboring validated grasps across failed intervals in the object's frame."""
from side_reach import *
sys.path.insert(0,str(run/"a1-hoi-quality"))
from quality import ArmSkin,Human,table_distance
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
import shutil
def fill(k,n,s,version,dest):
 m,d,h,g,ev,b,end,tri,T,c,u=frames(k,n,s);dr=out/version/'final'/k;d=np.load(dr/'worker.npz');G=h.fk(d['local'],d['world_transform']);W=G[:,h.idx(s+'_Hand')];freq=np.load(dr/'native-contacts-after.npz');op=freq['patch_opposed'];depth=freq['depth'];N=len(G);ids=np.arange(b,end);fit=read(Path(m['layout'])/'fit.json');A=ArmSkin(Human(),s,d['local'],d['world_transform']);p,_=A.vertices();floor=table_distance(p,fit).amin(1).cpu().numpy()*1000
 good=op&(depth[-len(op):]<3.05)&(floor[b:end]>=-.75);valid=ids[good]
 if not len(valid):raise ValueError('no supported reference pose')
 print('reference frames',len(valid),'/',len(good),'range',valid[0],valid[-1],flush=True)
 idx=np.arange(N);prev=valid[np.maximum(0,np.searchsorted(valid,idx,side='right')-1)];nxt=valid[np.minimum(len(valid)-1,np.searchsorted(valid,idx))];wgt=smooth((idx-prev)/np.maximum(1,nxt-prev));Wobj=np.linalg.inv(T)@W
 def rot(A,B):
    return A@exp(logrot(A.transpose(0,2,1)@B)*wgt[:,None])
 wr=Wobj[prev].copy();wr[:,:3,3]+=wgt[:,None]*(Wobj[nxt,:3,3]-wr[:,:3,3]);wr[:,:3,:3]=rot(wr[:,:3,:3],Wobj[nxt,:3,:3]);l=d['local'][:,:,:3,:3];finger=l.copy()
 for j,nm in enumerate(h.names):
    if nm.startswith(s+'_') and any(f in nm for f in ['Thumb','Mid','Index','Ring','Pinky']):finger[:,j]=rot(l[prev,j],l[nxt,j])
 phase=np.zeros(N);phase[b:end]=~good
 # The same transported endpoint also provides a continuous ingress/egress.
 if not good[0]:phase[max(0,b-14):b]=smooth(np.arange(min(b,14))/min(b,14))
 if not good[-1] and end<N:phase[end:min(end+14,N)]=1-smooth(np.arange(min(14,N-end))/14)
 ident=str(sum(map(ord,version+dest)));temp=out/'bridges'/k;temp.mkdir(parents=True,exist_ok=True);np.savez(temp/(ident+'.npz'),wrist=T@wr,fingers=finger,phase=phase,version=version);opt='bridge:'+ident
 solve(k,n,s,opt,1);source=out/('reach'+opt)/'final'/k;dst=out/dest/'final'/k;dst.mkdir(parents=True,exist_ok=True)
 for f in ['source.json','worker.npz']:shutil.copy2(source/f,dst/f)
if __name__=='__main__':
 with threadpool_limits(1):fill(*sys.argv[2:7])
