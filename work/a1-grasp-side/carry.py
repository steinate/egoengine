from side_reach import *
from contextlib import redirect_stdout
import io
def go(k,name,s):
 m,d,h,g,e,b,end,tri,T,c,u=frames(k,name,s);opts=[]
 for v in ['surface','projected','cad']:
    dr=out/v/'final'/k
    if not (dr/'native-contacts-after.npz').exists():continue
    z=np.load(dr/'native-contacts-after.npz');ok=z['opposed'];dep=z['depth'][-len(ok):];D_=np.load(dr/'worker.npz');G=h.fk(D_['local'],D_['world_transform']);w,p=pose(h,G,s);M=T[b]@np.linalg.inv(T[b:end]);p=(M[:,:3,:3]@p[b:end,:,None])[:,:,0]+M[:,:3,3];w=(M[:,:3,:3]@w[b:end,:,None])[:,:,0]+M[:,:3,3]
    own=(p-c)@u;wown=(w-c)@u;valid=np.where(ok&(dep<3.1)&(own>.009)&(wown>.004))[0]
    if not len(valid):continue
    sample=np.unique(np.r_[valid[::max(1,len(valid)//3)],valid[np.argmin(dep[valid])]])[:5];print(v,'own-side good source grasps',len(valid),sample+b,flush=True)
    for t in sample:
       a=v+':'+str(int(t+b))
       with redirect_stdout(io.StringIO()):solve(k,name,s,a,16)
       dat=np.load(out/('reach'+a)/'final'/k/'reach.npz');sel=(dat['i']>=b)&(dat['i']<end);err=np.linalg.norm(dat['err'][sel],axis=1)*1000;score=np.quantile(err,.9)+.45*err.max()+dep[t];opts.append((score,a));print(a,round(score,2),flush=True)
 if not opts:return
 score,a=min(opts);print('chosen',a,score,flush=True);solve(k,name,s,a,1)
 import shutil
 dr=out/('reach'+a)/'final'/k;dest=out/'carry'/'final'/k;dest.mkdir(parents=True,exist_ok=True)
 for f in ('worker.npz','source.json'):shutil.copy2(dr/f,dest/f)
if __name__=='__main__':
 with threadpool_limits(1):go(*sys.argv[2:5])
