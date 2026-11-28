"""Taper the approach digit velocity or choose a continuous post-pour elbow swivel."""
from fit_surface import *

def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input']
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));e,=cfg['interaction_windows']
    z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);opt=read(root/'options.json');side=e['side']
    state={}
    if 'Baijiu' in k:
        for d in ('Thumb','Index','Mid','Ring','Pinky'):
            for i in (1,2,3):
                j=names.index(side+'_'+d+str(i));R0=x[0,j,:3,:3];r=Rotation.from_matrix(R0.T@x[:,j,:3,:3]).as_rotvec()
                x[:,j,:3,:3]=R0@Rotation.from_rotvec(gaussian_filter1d(r,opt['sigma'],axis=0,mode='nearest')).as_matrix()
    else:
        sh,el,wr=[names.index(side+'_'+n) for n in ('Upperarm','Forearm','Hand')]
        axis=unit(g[:,wr,:3,3]-g[:,sh,:3,3]);t=np.arange(len(x))-e['end_exclusive']-8
        weight=np.exp(-.5*(t/18)**2);Q=Rotation.from_rotvec(axis*(np.deg2rad(opt['swivel'])*weight[:,None])).as_matrix()
        U=Q@g[:,sh,:3,:3];F=Q@g[:,el,:3,:3]
        x[:,sh,:3,:3]=g[:,prior['parents'][sh],:3,:3].transpose(0,2,1)@U
        x[:,el,:3,:3]=U.transpose(0,2,1)@F
        x[:,wr,:3,:3]=F.transpose(0,2,1)@g[:,wr,:3,:3];state['elbow_weight']=weight
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[*cfg['refit']['contact_solver'],dict(polish=opt,parent_sha256=sha(src))],state)
for k in jobs:solve(k)
