from fit_drawer import *
m=loadcache(D/'meshes/storagefurniture_middle/StorageFurniture7-push.npz')
def uv(f,q,cm=None,vertices=None):
 v=m['v'].copy();v[m['g']]=tp(mo(m,q),v[m['g']]);base=roots[f] if cm is None else cm
 if vertices is not None:v=v[vertices]
 xyz=tp(np.linalg.inv(ex[f])@base,v*m['scale']);return np.stack([K[0,2]-K[0,0]*xyz[:,0]/xyz[:,2],K[1,2]+K[1,1]*xyz[:,1]/xyz[:,2]],1)
if __name__=='__main__':
 for f in [0,146]:
  im=source_frame(f)[:300,:250].copy()
  for j in range(0,250,20):cv2.line(im,(j,0),(j,299),(0,140,90),1);cv2.putText(im,str(j),(j,13),0,.34,(30,0,200),1)
  for i in range(20,300,20):cv2.line(im,(0,i),(249,i),(50,140,90),1);cv2.putText(im,str(i),(220,i),0,.34,(30,0,200),1)
  cv2.imwrite(str(out/f'source{f}.png'),cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST))
 print('scale',m['scale'],m['axis'],m['v'].min(0),m['v'].max(0))
 for g in [0,1]:
  p=m['v'][m['g']==g]*m['scale']; print(g,np.round([p.min(0),p.max(0)],4));print([[(round(float(v),4),int(n)) for n,v in sorted(zip(*np.unique(np.round(p[:,i],4),return_counts=True)[::-1]),reverse=True)[:10]] for i in range(3)])
