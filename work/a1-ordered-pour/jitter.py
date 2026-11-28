from model import *
for k in KEYS:
 c=context_for(k);f=c['b'];e=c['e'];d=folder/'ordered_smooth'/k;z=np.load(d/'worker.npz');g=fk(z['local'],prior['parents'],z['world_transform']);w=g[:,c['wr']];O=c['O'];F=c['F'];centre=np.r_[F['centers'][abs(F['z']*1000-c['mid']).argmin()],c['mid']*.001];pivot=(O[:,:3,:3]@centre+O[:,:3,3])*1000
 p=w[:,:3,3]*1000;ac=np.linalg.norm(np.diff(p,n=2,axis=0),axis=1);j=ac.argmax()+1
 print(k,j,'wrist',np.round(np.diff(p[j-2:j+3],axis=0),1).tolist(),'axispoint',np.round(np.diff(pivot[j-2:j+3],axis=0),1).tolist(),'angle',np.round(R.from_matrix(O[j-3:j+2,:3,:3].transpose(0,2,1)@O[j-2:j+3,:3,:3]).magnitude()*180/np.pi,1),flush=True)
