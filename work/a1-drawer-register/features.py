from landmarks import *
def corners():
 for gr in [False,True]:
  v=m['v']*m['scale'];pix=uv(0,0)
  pts=np.unique(np.round(np.c_[v,pix],4),axis=0)
  pts=pts[(abs(pts[:,1])>.09)&(pts[:,0]<-.122)]
  for sg in [-1,1]:
   sel=pts[pts[:,1]*sg>.09]
   if sg<0:continue
   for z in [-.20,-.15,-.04,-.01,.00,.10,.11,.18,.198]:
    p=sel[np.argmin(abs(sel[:,2]-z)+abs(sel[:,0]+.15)*.28)];print(np.round(p[:3],4),np.round(p[3:],1))
  break
 for x0 in [-.14,.1424]:
  for y in [-.104,.105]:
   for z in [-.2018,.1985]:
    v=m['v']*m['scale'];id=np.linalg.norm(v-[x0,y,z],axis=1).argmin();print('body',np.round(v[id],4),np.round(uv(0,0)[id]))
 for f,q in [(0,.12),(146,0)]:
  for y in [-.099,.1008]:
   for z in [-.011,.1122]:
    ids=np.where(m['g'])[0];id=ids[np.linalg.norm(m['v'][ids]*m['scale']-[-.15,y,z],axis=1).argmin()];print('drawer',id,np.round(m['v'][id]*m['scale'],4),np.round(uv(f,q)[id],1))
if __name__=='__main__':corners()
