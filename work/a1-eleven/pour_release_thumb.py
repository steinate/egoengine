"""Track the true exterior handle patch as the thumb releases at the end of pouring."""
from fit_surface import *
from scipy.optimize import differential_evolution
from scipy.ndimage import map_coordinates
def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input'];opt=read(root/'options.json')
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));e=cfg['interaction_windows'][0];s=e['side'];a,b=e['start'],e['end_exclusive']
    z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);F=np.load(run/'a1-pour-grip'/k/'feature.npz')
    obj=run/'a1-hoi-quality'/k/'objects'/e['object'];T=np.load(obj/'field.npz')['T'];tri=np.load(obj/'tri.npz')['tri']
    scene=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));skin=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);ids=skin.tip[0]
    joints=[names.index(s+'_Thumb'+str(i)) for i in (1,2,3)];fr=np.arange(b-8,b);dt=np.arange(len(x))-(b-1);weight=np.exp(-.5*(dt/np.where(dt<0,opt['lead'],9))**2)
    base=g[fr].astype(float);L=x[fr][:,joints].astype(float);cc=F['centers'];zz=F['z']
    volume=F['grid'];grid_lo=F['lo'];grid_hi=F['hi'];dirs=F['dirs'];profile=F['profile'];z0=F['z0'];z1=F['z1']
    def angles(q):return np.array([[q[0],q[1],q[2]],[0,0,q[3]],[0,0,q[3]*.65]])
    def loss(q):
        G=base.copy();d=Rotation.from_rotvec((weight[fr,None,None]*np.deg2rad(angles(q))[None]).reshape(-1,3)).as_matrix().reshape(-1,3,3,3);local=L.copy();local[:,:,:3,:3]=L[:,:,:3,:3]@d
        for l,j in enumerate(joints):G[:,j]=G[:,prior['parents'][j]]@local[:,l]
        P=skin.coef[ids]@G[:,skin.bones,:3,:].transpose(0,1,3,2).reshape(len(fr),-1,3)
        local=(P-T[fr,None,:3,3])@T[fr,:3,:3];out=scene.compute_closest_points(tensor(local),nthreads=1);cp=out['points'].numpy();up=cp@T[a,:3,:3].T+T[a,:3,3];nr=out['primitive_normals'].numpy()@T[a,:3,:3].T
        ii=np.searchsorted(zz,up[:,:,2]).clip(0,len(zz)-1);xy=up[:,:,:2]-cc[ii];rad=unit(xy);dist=np.linalg.norm(cp-local,axis=2)*1000;dot=abs((rad*nr[:,:,:2]).sum(2))
        diff=(xy@dirs.T-profile[ii]).max(2)
        err=dist+1000*(np.maximum(z0+.001-up[:,:,2],0)+np.maximum(up[:,:,2]-z1+.001,0)+np.maximum(abs(diff)-.0018,0))+18*np.maximum(.55-dot,0)
        gap=np.sort(err,axis=1)[:,5];bad=np.maximum(0,gap-1.7)
        vol=volume;xyz=local@T[a,:3,:3].T+T[a,:3,3]
        coords=(xyz-grid_lo)*(np.array(vol.T.shape)-1)/(grid_hi-grid_lo);sd=map_coordinates(vol.T,coords.reshape(-1,3).T,order=1,mode='nearest').reshape(len(fr),-1)*1000
        return 4*bad.max()**2+(bad**2).sum()+8*max(0,-.5-sd.min())**2+.015*np.dot(q,q)
    sol=differential_evolution(loss,[(-18,18)]*4,maxiter=35,popsize=5,seed=273,polish=True)
    for l,j in enumerate(joints):
        x[:,j,:3,:3]=x[:,j,:3,:3]@Rotation.from_rotvec(weight[:,None]*np.deg2rad(angles(sol.x)[l])).as_matrix()
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[*cfg['refit']['contact_solver'],dict(release_thumb_angles_deg=sol.x.tolist(),options=opt)],dict(weight=weight))
for k in jobs:solve(k)
