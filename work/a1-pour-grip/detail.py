"""A separate fixed review camera, with the original head camera kept as the default."""
from feature import inputs,model,rings
from refit import *
from scipy.ndimage import minimum_filter
def build(k,v):
    name,s,(m,d,h,g,e,b,end,tri,T,_,u)=inputs(k);F=model(k,tri,T,b);dest=out/('pour-'+v);base=dest/'review/tasks'/k;target=dest/'review/detail'/k;target.mkdir(exist_ok=True,parents=True);meta=read(base/'input.json');w=dict(np.load(meta['worker']));hpose=h.fk(w['local'],w['world_transform']);A=ArmSkin(Human(),s,w['local'],w['world_transform']);ix=np.unique(np.linspace(b,end-1,19).astype(int));P,_=A.vertices(ix);P=P.cpu().numpy();J=A.js;groups=[np.flatnonzero(np.isin(A.dom,J[4+i*3:7+i*3])) for i in range(5)];arm=hpose[ix,h.idx(s+'_Forearm'),:3,3];wrist=hpose[ix,h.idx(s+'_Hand'),:3,3]
    O=T@np.linalg.inv(T[b]);C=O[:,:3,:3]@F['center']+O[:,:3,3];center=(C[ix].max(0)+C[ix].min(0))/2;cloud=tri.reshape(-1,3);rng=np.random.default_rng(711);verts=cloud[rng.integers(len(cloud),size=4200)];obj=verts[None]@T[ix,:3,:3].transpose(0,2,1)+T[ix,None,:3,3]
    def camera(yaw,pitch):
        a,z=np.deg2rad([yaw,pitch]);forward=np.array([np.cos(a)*np.cos(z),np.sin(a)*np.cos(z),np.sin(z)]);eye=center+forward*.65;right=np.cross([0,0,1],forward);right/=np.linalg.norm(right);up=np.cross(forward,right);return eye,np.stack([right,up,forward],1)
    scores=[]
    for a in range(0,360,15):
        for z in [8,20,35,48]:
            eye,R=camera(a,z);pc=(P-eye)@R;oc=(obj-eye)@R;cc=(C[ix]-eye)@R;fx=min(980,float(np.min(np.r_[((145*.85)*(-cc[:,2])/(np.abs(cc[:,1])+.058)),((288*.9)*(-cc[:,2])/(np.abs(cc[:,0])+.083))])))
            def proj(val):
                dist=-val[:,:,2];xy=val[:,:,:2]/dist[:,:,None]*(fx*.5)+[160,90];return xy.round().astype(int),dist
            pix,dist=proj(pc);ox,oz=proj(oc);vis=[];occ=[]
            for j in range(len(ix)):
                zz=np.full((180,320),np.inf)
                for uv,dd in [(pix[j],dist[j]),(ox[j],oz[j])]:
                    x,y=uv.T;ok=(x>=0)&(x<320)&(y>=0)&(y<180);np.minimum.at(zz,(y[ok],x[ok]),dd[ok])
                zz=minimum_filter(zz,size=3);reg=[]
                for gg in groups:
                    x,y=pix[j,gg].T;ok=(x>=0)&(x<320)&(y>=0)&(y<180);reg.append((dist[j,gg][ok]<zz[y[ok],x[ok]]+.006).sum()/len(gg))
                vis.append(min(reg[0],np.mean(reg[1:]))+.33*np.mean(reg));axis=arm[j]-wrist[j];axis/=np.linalg.norm(axis);cam=eye-wrist[j];cam/=np.linalg.norm(cam);occ.append(max(0,axis@cam-.28))
            scores.append((np.mean(vis)-np.mean(occ)*.45+fx*.00014,a,z,fx))
    score,a,z,fx=max(scores);eye,R=camera(a,z);M=np.eye(4);M[:3,:3]=R;M[:3,3]=eye;cv=M@np.diag([1.,-1.,-1.,1.]);data=dict(np.load(base/'extrinsics.npz'));N=len(T)
    for nm,mt in [('T_world_from_camera_cv',cv),('T_world_from_camera_usd',M),('T_camera_cv_from_world',np.linalg.inv(cv))]:data[nm]=np.repeat(mt[None],N,axis=0)
    data['K_fx_fy_cx_cy']=np.tile([fx,fx,320.,180.],(N,1));np.savez_compressed(target/'extrinsics.npz',**data);meta.update(full_body=True,K=[fx,fx,320.,180.],review_camera='independent fixed oblique grasp close-up');write(target/'input.json',meta);print(k,'inspection camera',a,z,fx,flush=True)
if __name__=='__main__':build(*sys.argv[2:4])
