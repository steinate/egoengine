"""Roll and slide a native precision pinch along the measured pen shaft to clear the table."""
from trajectory import *
k='insert_the_markpen_in_penholder_right_arm';row=specs[k];e=row['windows'][0];a=e['start'];b=e['end_exclusive'];s='R';sk=skins[s];wr=names.index('R_Hand')
v='trajectory';src=folder/v/k;z=dict(np.load(src/'worker.npz'));x=z['local'];g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr]
geo=Geometry(run,dict(row['input'],key=k));sc,M=surface(geo,e);T=np.linalg.inv(M)
d=run/'a1-hoi-quality'/k/'objects'/e['object'];tri=np.load(d/'tri.npz')['tri'].reshape(-1,3);field=np.load(d/'field.npz')['T'];ld=np.unique(tri,axis=0)
# Convert original CAD into the same metric coordinate frame as the contact tree.
world=ld@field[0,:3,:3].T+field[0,:3,3];V=world@M[0,:3,:3].T+M[0,:3,3];center=(V.min(0)+V.max(0))/2;axis=np.linalg.svd(V-V.mean(0),full_matrices=False)[2][0]
fr=np.arange(len(x));t=ease((fr-a+30)/30)*ease((b+29-fr)/30);fs=np.unique(np.r_[np.linspace(a,b-1,31).astype(int),np.arange(208,323,8)])
Ps=np.stack([sk.points(g[i])*.001@M[i,:3,:3].T+M[i,:3,3] for i in fs]);cs=np.array(tables[k]['corners']);eq=ConvexHull(cs[:,:2]).equations;results=[]
ids=np.unique(np.concatenate([np.arange(0,Ps.shape[1],9)]+[q[::4] for q in sk.tip]));V=Ps[:,ids]
for angle in range(-160,161,10):
    rot=R.from_rotvec(axis*np.deg2rad(angle)*t[fs,None]).as_matrix()
    pp=(V-center)@rot.transpose(0,2,1)+center
    for shift in range(-40,41,5):
        vv=pp+axis*(shift*.001)*t[fs,None,None];ww=vv@T[fs,:3,:3].transpose(0,2,1)+T[fs,None,:3,3]
        under=np.minimum(-(ww[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),np.median(cs[:,2])-ww[:,:,2]).max()*1000
        di=sc.compute_distance(tensor(vv.reshape(-1,3)),nthreads=1).numpy().reshape(vv.shape[:2])*1000;gaps=[]
        for p in sk.tip[:3]:
            j=np.flatnonzero(np.isin(ids,p));gaps.append(np.partition(di[:,j],2,axis=1)[:,2])
        gap=np.maximum(gaps[0],np.minimum(gaps[1],gaps[2]))[fs>=a].max()
        cost=100*max(under-2,0)**2+50*max(gap-2.5,0)**2+.003*angle**2+.008*shift**2
        results.append((cost,angle,shift,under,gap))
best=[]
for item in sorted(results):
    if all(abs(item[1]-q[1])>16 or abs(item[2]-q[2])>8 for q in best):best.append(item)
    if len(best)==5:break
for i,(cost,angle,shift,u,gap) in enumerate(best):
    rot=R.from_rotvec(axis*np.deg2rad(angle)*t[:,None]).as_matrix();rel=M@W;rel[:,:3,:3]=rot@rel[:,:3,:3];rel[:,:3,3]=(rot@(rel[:,:3,3]-center)[:,:,None])[:,:,0]+center+axis*shift*.001*t[:,None]
    new=T@rel;xx=x.copy();realize(xx,g,s,new);label='penaxis'+str(i);o=folder/label/k;o.mkdir(parents=True,exist_ok=True);np.savez_compressed(o/'worker.npz',**dict(z,local=xx));(o/'config.json').write_text(json.dumps(dict(parent=v,shaft_body_axis=axis.tolist(),center=center.tolist(),roll_deg=angle,slide_mm=shift,table_mm=float(u),estimated_pad_gap_mm=float(gap),source_sha256=sha(src/'worker.npz'),worker_sha256=sha(o/'worker.npz'),solver_sha256=sha(__file__))));print(label,angle,shift,u,gap,flush=True)
