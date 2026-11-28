from feature import inputs
from targets import *
k,version=sys.argv[2:4];_,s,(m,d,h,G,e,b,end,tri,T,c,u)=inputs(k);z=np.load(out/('pour-'+version)/'final'/k/'feature-frames.npz');idx=np.arange(len(T));x=z['depth'];print('hold',b,end,'tilt deg',Rotation.from_matrix(T[:,:3,:3]@np.linalg.inv(T[b,:3,:3])).magnitude().max()*180/np.pi)
for flag,mask in [('depth',x>3.45),('opposed',(idx>=b)&(idx<end)&~z['opposed'])]:
 ii=np.flatnonzero(mask);chunks=np.split(ii,np.flatnonzero(np.diff(ii)>1)+1);print(flag,[(a[0],a[-1],round(x[a].max(),1)) for a in chunks if len(a)])
for i in [b-35,b-10,b,b+10,end-19,end-12,end-7,end-3,end,min(end+8,len(T)-1)]:
 print(i,'xyz shift / speed mm',np.round((T[i,:3,3]-T[b,:3,3])*1000,1),np.linalg.norm(T[i,:3,3]-T[i-1,:3,3])*1000,'tilt',round(Rotation.from_matrix(T[i,:3,:3]@np.linalg.inv(T[b,:3,:3])).magnitude()*180/np.pi,1))
