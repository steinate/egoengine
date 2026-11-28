"""Fit a unilateral inside-face push to the handleless, already ajar microwave door."""
from lock import *
from scipy.spatial.transform import Rotation
from gate import spans
from grade import joint_limits
from pathlib import Path

KEY='open_the_microwave_right_arm_part2'
ROW=specs[KEY]
path=folder/'locked'/KEY/'worker.npz'
model=np.load(run/'a1-microwave-family/profiles'/KEY/'model.npz')
T=model['T'];tri=model['tri'];WID,TH,H=tri.max((0,1));nf=len(T)
skin=skins['R'];wr=names.index('R_Hand')
js=[names.index('R_'+d+str(j)) for d in DIGITS for j in (1,2,3)]
door=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
original=dict(np.load(path));x=original['local'];g=fk(x,prior['parents'],original['world_transform']);W=g[:,wr]
stage=Usd.Stage.Open(ROW['input']['stage']);base=stage.GetPrimAtPath('/World/Mechanism');chunks=[]
for child in Usd.PrimRange(base,Usd.TraverseInstanceProxies()):
    if not child.IsA(UsdGeom.Mesh):continue
    mesh=UsdGeom.Mesh(child);name=str(child.GetPath()).lower()
    if 'contact_link' in name or 'collis' in name or mesh.ComputeVisibility(0)=='invisible' or mesh.ComputePurpose() in ('guide','proxy'):continue
    vs=triangles(child).reshape(-1,3);tr=np.asarray(mesh.ComputeLocalToWorldTransform(0)).T;chunks.append(vs@tr[:3,:3].T+tr[:3,3])
p=np.concatenate(chunks);shell=objtree(p,np.arange(len(p)).reshape(-1,3));xf=UsdGeom.Xformable(base)
B=np.array([np.asarray(xf.ComputeLocalToWorldTransform(f)).T for f in range(nf)]);to_shell=B[0]@np.linalg.inv(B)
def transform(M,P):return P@M[:3,:3].T+M[:3,3]
def basis(forward,normal):
    v=unit(forward);n=unit(normal-(normal@v)*v)
    return np.stack((v,n,np.cross(v,n)),axis=1)
def signed(sc,p):return sc.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy()
def hand_shape(flex):
    ref=prior['rest'][js,:3,:3].copy()
    for d in range(1,5):
        for j in range(3):
            ang=flex[j]+(d-1)*flex[3]
            ref[d*3+j]=ref[d*3+j]@R.from_rotvec([0,0,np.deg2rad(ang)]).as_matrix()
    raw=x[100:101].copy();raw[:,js,:3,:3]=ref
    G=fk(raw,prior['parents'],original['world_transform'])[0];points=(skin.points(G)*.001-G[wr,:3,3])@G[wr,:3,:3]
    tips=np.stack([points[q].mean(0) for q in skin.tip])
    bases=np.stack([(G[j,:3,3]-G[wr,:3,3])@G[wr,:3,:3] for j in js[::3]])
    f=tips[1:3].mean(0)-bases[1:3].mean(0);p=np.cross(bases[1]-bases[4],f)
    return ref,points,basis(f,p)
def search():
    opt=[]
    for shape in [(7,12,8,4),(13,22,12,6),(15,31,16,7),(24,32,17,5),(5,12,5,10),(7,20,10,14)]:
        ref,P,basis0=hand_shape(shape)
        for deg in [-60,-40,-20,0,20,40,60]:
            for tilt in [-35,-18,0,18,35]:
                f=np.array([-np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(tilt)),np.sin(np.deg2rad(deg))])
                # Construct a proper world rotation even though the stored leaf frame is left-handed.
                orient=basis(T[0,:3,:3]@f,T[0,:3,1])@basis0.T
                Q=T[0,:3,:3].T@orient;v=P@Q.T
                for ix in [1,2]:
                    pad=v[skin.tip[ix]];touch=pad[pad[:,1].argsort()[-5:]].mean(0)
                    for ux in (.83,.9,.95):
                        for h in (.55,.72,.86):
                            center=np.array([WID*ux,0,H*h]);res=door.cast_rays(tensor([[center[0],-.07,center[2],0,1,0]]),nthreads=1)['t_hit'].numpy()[0]
                            if not np.isfinite(res):continue
                            center[1]=-.07+res-.00065;t=center-touch;pp=v+t
                            d=signed(door,pp[::5]);housing=signed(shell,transform(to_shell[0]@T[0],pp[::5]))
                            depth=max(0,-d.min()*1000);body=max(0,-housing.min()*1000)
                            if depth>5 or body>7:continue
                            q=door.compute_closest_points(tensor(pp[np.concatenate(skin.tip[1:4])]),nthreads=1);a=q['points'].numpy();n=q['primitive_normals'].numpy()
                            dx=pp[np.concatenate(skin.tip[1:4])]-a;dist=np.linalg.norm(dx,axis=1);dot=np.where((dx*n).sum(1)>=0,1,-1)*n[:,1];inner=(dot<-.60)&(dx[:,1]<.0001)&(dist<.003)
                            counts=[inner[sum(map(len,skin.tip[1:j])):sum(map(len,skin.tip[1:j+1]))].sum() for j in (1,2,3)]
                            if max(counts)<3:continue
                            rel=np.eye(4);rel[:3,:3]=Q;rel[:3,3]=t
                            Rw=T@rel;ids=[88,140,200,276];err=R.from_matrix(W[ids,:3,:3].transpose(0,2,1)@Rw[ids,:3,:3]).magnitude()
                            # Cost includes comfortable wrist travel, two loaded fingers and a clear shell.
                            cost=15*max(0,depth-.7)**2+22*max(0,body-.7)**2+18*(sum(n>=3 for n in counts)<2)+4*err.max()**2+60*np.linalg.norm(Rw[ids,:3,3]-W[ids,:3,3],axis=1).max()+2*max(0,(WID-t[0])*100)**2
                            opt.append((cost,shape,deg,tilt,ux,h,ix,rel,ref))
    return sorted(opt,key=lambda r:r[0])
def generate():
    opts=search();print('options',len(opts),flush=True);selected=[]
    for o in opts:
        if all(np.linalg.norm(o[7][:3,3]-q[7][:3,3])>.011 or abs(o[2]-q[2])+abs(o[3]-q[3])>=25 for q in selected):selected.append(o)
        if len(selected)==16:break
    for i,(cost,shape,deg,tilt,ux,h,ix,rel,ref) in enumerate(selected):
        base=x.copy();desired=T@rel;t=np.arange(nf);w=ease((t-12)/74)
        # Enter from the free side of the door, clear of the control panel and of the top lip.
        off=np.zeros((nf,3));off[:,0]=.075*(1-ease((t-49)/36));off[:,2]=.060*(1-ease((t-35)/49))
        desired[:,:3,3]+=(T[:,:3,:3]@off[:,:,None])[:,:,0];goal=W.copy()
        goal[:,:3,3]+=(desired[:,:3,3]-W[:,:3,3])*w[:,None]
        goal[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(W[:,:3,:3].transpose(0,2,1)@desired[:,:3,:3]).as_rotvec()*w[:,None]).as_matrix()
        realize(base,g,'R',goal);fingers(base,js,ref,w)
        d=folder/'outward-trials'/str(i);d.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(d/'worker.npz',**dict(original,local=base))
        (d/'config.json').write_text(json.dumps(dict(task=KEY,source_sha256=sha(path),worker_sha256=sha(d/'worker.npz'),material_wrist=rel.tolist(),index=ix,flex=shape,contact_height=h,contact_width=ux,tilt=tilt,azimuth=deg,solver_sha256=sha(__file__),mode='unilateral inner-face push')))
        print(i,round(cost,2),flush=True)
if __name__=='__main__':generate()
