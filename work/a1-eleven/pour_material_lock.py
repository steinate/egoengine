"""Lock an already supported material grasp across transport, including the last held frame."""
from fit_surface import *
from audit import DIGITS

def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input']
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));e=cfg['interaction_windows'][0];side=e['side'];a,b=e['start'],e['end_exclusive']
    z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);opt=read(root/'options.json')
    obj=run/'a1-hoi-quality'/k/'objects'/e['object'];T=np.load(obj/'field.npz')['T'];W=g[:,names.index(side+'_Hand')];f=opt.get('ref',{}).get(k,(a+b)//2)
    desired=T@(np.linalg.inv(T[f])@W[f]);L=np.linalg.inv(W)@desired;L[:a]=L[a];L[b:]=L[b-1]
    n=len(x);fr=np.arange(n);w=np.clip((fr-a+18)/18,0,1)*np.clip((b+24-fr)/24,0,1);w=w*w*(3-2*w)
    if opt.get('end_only'):w*=np.clip((fr-b+48)/40,0,1)
    Q=Rotation.from_matrix(L[:,:3,:3]).as_rotvec()*w[:,None];v=L[:,:3,3]*w[:,None]
    reach(x,g,side,(W[:,:3,:3]@v[:,:,None])[:,:,0],W[:,:3,:3]@Rotation.from_rotvec(Q).as_matrix())
    for name in DIGITS:
        for j in range(1,4):
            u=names.index(side+'_'+name+str(j));orig=x[:,u,:3,:3].copy();q=Rotation.from_matrix(orig.transpose(0,2,1)@orig[f]).as_rotvec()
            x[:,u,:3,:3]=orig@Rotation.from_rotvec(q*w[:,None]).as_matrix()
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[*cfg['refit']['contact_solver'],dict(material_lock_frame=f,options=opt,parent_sha256=sha(src))],dict(weight=w,locked_material_from_wrist=np.linalg.inv(T[f])@W[f]))
for k in jobs:solve(k)
