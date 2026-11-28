from refit import *
k='pour_redwine_right_arm'
m,d,h,g,e,b,end,tri,T,c,u=frames(k,'decanter','R')
for v in sys.argv[2:]:
 path=out/v/'final'/k/'worker.npz' if v!='old' else src/'final'/k/'worker.npz'
 d=np.load(path);A=ArmSkin(Human(),'R',d['local'],d['world_transform']);P,G=A.vertices();ts=tensor(T);X=(P-ts[:,None,:3,3])@ts[:,:3,:3];ext=Exterior(tri,T[0,2,:3]);sd=ext.distance(X).cpu().numpy();j=sd.argmin(1);mins=sd.min(1);f=mins.argmin();j_=j[f];print(v,'quantiles',np.quantile(mins,[0,.2,.5,.8,1]).round(4),'worst',f,h.names[A.dom[j_]],'relative xyz at b',((P[b].cpu().numpy()-c)[j[b]]).round(3))
 for i in (b,b+30,204,400,606,680):print(i,[(h.names[J],round(float(sd[i,A.dom==J].min())*1e3,1)) for J in np.unique(A.dom) if sd[i,A.dom==J].min()<-.002],flush=True)
