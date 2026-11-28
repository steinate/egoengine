"""Prepare the last supported hand pose before the recorded vessel is released."""
from fit_surface import *
def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input'];opt=read(root/'options.json')
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));e=cfg['interaction_windows'][0];s=e['side'];a,b=e['start'],e['end_exclusive']
    z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);W=g[:,names.index(s+'_Hand')]
    T=np.load(run/'a1-hoi-quality'/k/'objects'/e['object']/'field.npz')['T'];f=b-12;goal=T[b-1]@np.linalg.inv(T[f])@W[f];L=np.linalg.inv(W[b-1])@goal
    dt=np.arange(len(x))-(b-1);weight=np.exp(-.5*(dt/np.where(dt<0,opt['lead'],opt['tail']))**2)*opt['fraction']
    delta=(W[:,:3,:3]@L[:3,3])*weight[:,None]
    R=Rotation.from_rotvec(Rotation.from_matrix(L[:3,:3]).as_rotvec()*weight[:,None]).as_matrix()
    reach(x,g,s,delta,W[:,:3,:3]@R)
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[*cfg['refit']['contact_solver'],dict(anticipate_release=opt,reference_frame=f)],dict(compensation=delta))
for k in jobs:solve(k)
