"""Roll the palm about the two contacting skin patches without displacing the pinch."""
from trajectory import *
k='insert_the_markpen_in_penholder_right_arm';row=specs[k];e=row['windows'][0];s='R';sk=skins[s];wr=names.index('R_Hand');src=folder/'trajectory'/k;z=dict(np.load(src/'worker.npz'));x=z['local'];g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr];geo=Geometry(run,dict(row['input'],key=k));sc,M=surface(geo,e);n=len(g);fr=np.arange(n);T=np.linalg.inv(M);cs=np.array(tables[k]['corners']);eq=ConvexHull(cs[:,:2]).equations
f=268;P=sk.points(g[f])*.001@M[f,:3,:3].T+M[f,:3,3];res=sc.compute_closest_points(tensor(P),nthreads=1);Q=res['points'].numpy();N=res['primitive_normals'].numpy();N*=np.where(((P-Q)*N).sum(1)[:,None]<0,-1.,1.);ds=np.linalg.norm(P-Q,axis=1);best=[]
for i in sk.tip[0][ds[sk.tip[0]]<.0035]:
 for digit in (1,2):
    for j in sk.tip[digit][ds[sk.tip[digit]]<.0035]:
        u=unit(Q[j]-Q[i])
        if N[i]@u<-.2 and N[j]@u>.2 and N[i]@N[j]<-.4:best.append((float(ds[i]+ds[j]),i,j))
if not best:raise ValueError('no pinch axis')
_,i,j=min(best);center=(Q[i]+Q[j])/2;axis=unit(Q[j]-Q[i]);tt=ease((fr-184)/30)*ease((351-fr)/29)
fs=np.arange(185,351,3);pts=np.stack([sk.points(g[f])*.001@M[f,:3,:3].T+M[f,:3,3] for f in fs]);scores=[]
for ang in range(-95,96,3):
    rot=R.from_rotvec(axis*np.deg2rad(ang)*tt[fs,None]).as_matrix();V=(pts-center)@rot.transpose(0,2,1)+center;world=V@T[fs,:3,:3].transpose(0,2,1)+T[fs,None,:3,3];under=np.minimum(-(world[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),np.median(cs[:,2])-world[:,:,2]).max()*1000
    sd=sc.compute_signed_distance(tensor(V[::3,::4].reshape(-1,3)),nsamples=3,nthreads=1).numpy().min()*1000
    scores.append((max(0,under-2)**2+3*max(0,-sd-2)**2+.0015*ang**2,ang))
work=[]
for _,ang in sorted(scores):
    if all(abs(ang-b)>4 for b in work):work.append(ang)
    if len(work)==6:break
for idx,ang in enumerate(work):
    rot=R.from_rotvec(axis*np.deg2rad(ang)*tt[:,None]).as_matrix();rel=M@W;rel[:,:3,:3]=rot@rel[:,:3,:3];rel[:,:3,3]=(rot@(rel[:,:3,3]-center)[:,:,None])[:,:,0]+center;x1=x.copy();realize(x1,g,s,T@rel);o=folder/('pinchroll'+str(idx))/k;o.mkdir(exist_ok=True,parents=True);np.savez_compressed(o/'worker.npz',**dict(z,local=x1));(o/'config.json').write_text(json.dumps(dict(parent='trajectory',material_axis=axis.tolist(),center=center.tolist(),angle_deg=ang,worker_sha256=sha(o/'worker.npz'),source_sha256=sha(src/'worker.npz'),solver_sha256=sha(__file__))));print(idx,ang,flush=True)
