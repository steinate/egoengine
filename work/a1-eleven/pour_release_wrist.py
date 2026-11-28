"""Select a small wrist rotation that preserves opposed contact as the handle leaves."""
from fit_surface import *
from scipy.optimize import differential_evolution

def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input']
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));e=cfg['interaction_windows'][0];s=e['side'];a,b=e['start'],e['end_exclusive'];opt=read(root/'options.json')
    z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);j=names.index(s+'_Hand');W=g[:,j]
    base=run/'a1-hoi-quality'/k/'objects'/e['object'];T=np.load(base/'field.npz')['T'];O=T[a]@np.linalg.inv(T)
    sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);ids=np.concatenate([v[::3] for v in sk.tip])
    groups=np.split(np.arange(len(ids)),np.cumsum([len(v[::3]) for v in sk.tip])[:-1])
    F=np.load(run/'a1-pour-grip'/k/'feature.npz');heights=F['z']*1000;cent=F['centers']*1000;profile=F['profile']*1000;dirs=F['dirs'][::2]
    fr=np.arange(b-10,b);n=len(x);dt=np.arange(n)-(b-1);gain=np.exp(-.5*(dt/np.where(dt<0,opt['lead'],6))**2)
    cloud=np.stack([(sk.points(g[t])[ids]-W[t,:3,3]*1000)@W[t,:3,:3] for t in fr])
    reference=O[fr]@W[fr];refp=reference[:,None,:3,3]*1000
    def loss(ang):
        rot=Rotation.from_rotvec(np.deg2rad(ang)*gain[fr,None]).as_matrix();p=cloud@(reference[:,:3,:3]@rot).transpose(0,2,1)+refp
        idx=np.clip(np.searchsorted(heights,p[:,:,2]),0,len(heights)-1);delta=p[:,:,:2]-cent[idx]
        dist=(delta@dirs.T-profile[idx][:,:,::2]).max(2)
        err=abs(dist-.65)+np.maximum(0,F['z0']*1000+.4-p[:,:,2])+np.maximum(0,p[:,:,2]-F['z1']*1000+.4)
        gaps=np.stack([np.sort(err[:,gr],axis=1)[:,:3].mean(1) for gr in groups],axis=1)
        weak=np.maximum(gaps[:,0],np.sort(gaps[:,1:],axis=1)[:,1]);bad=np.maximum(0,weak-1.4)
        pen=np.maximum(0,-dist-.35)*((p[:,:,2]>F['z0']*1000)&(p[:,:,2]<F['z1']*1000))
        return 3*(bad**2).sum()+6*bad.max()**2+2*pen.max()**2+.023*np.dot(ang,ang)
    sol=differential_evolution(loss,[(-12,12)]*3,maxiter=28,popsize=7,seed=224,polish=True);x[:,j,:3,:3]=x[:,j,:3,:3]@Rotation.from_rotvec(np.deg2rad(sol.x)*gain[:,None]).as_matrix()
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[*cfg['refit']['contact_solver'],dict(anticipatory_wrist_deg=sol.x.tolist(),options=opt)],dict(weight=gain))
for k in jobs:solve(k)
