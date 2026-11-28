"""Correct terminal transport or pregrasp clearance without modifying the replay."""
from fit_surface import *

def solve(k):
    options=read(root/'options.json');row=next(r for r in rows if r['key']==k)
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'))
    m=row['config']['views'][row['recorded_view']]['input'];e,=cfg['interaction_windows']
    data=dict(np.load(src));x=data['local'].copy();g=fk(x,prior['parents'],data['world_transform'])
    a,b=e['start'],e['end_exclusive'];side=e['side'];w=names.index(side+'_Hand')
    T=np.load(run/'a1-hoi-quality'/k/'objects'/e['object']/'field.npz')['T'];W=g[:,w];F=np.load(run/'a1-pour-grip'/k/'feature.npz')
    frames=np.arange(len(x));delta=np.zeros((len(x),3));rot=np.zeros_like(delta)
    if 'Baijiu' in k:
        direction=W[a,:3,3]-F['center'];direction[2]=0;direction=unit(direction)
        t=np.clip((frames-a+42)/39,0,1)
        delta=np.sin(np.pi*t)[:,None]**2*(direction*options['arc_mm']+[0,0,options.get('up_mm',3)])/1000
    else:
        # Keep the episode's material contact towards the end of the grasp.
        # The adjacent velocity is extended across the release, not an object reset.
        G=T@(np.linalg.inv(T[(a+b)//2])@W[(a+b)//2])
        L=np.linalg.inv(W)@G;L[:a]=L[a];L[b:]=L[b-1]
        q=Rotation.from_matrix(L[:,:3,:3]).as_rotvec()
        to=frames-(b-1);end=.5+.5*np.cos(np.pi*np.clip(-to/50,0,1))
        end*=.5+.5*np.cos(np.pi*np.clip(to/80,0,1))
        if side=='R':
            early=np.exp(-.5*((frames-90)/12)**2);end=np.maximum(end,early)
        end*=options.get('fraction',1.)
        # Capping the required correction avoids asking the shoulder to track
        # sub-frame noise in the published object track.
        delta=(W[:,:3,:3]@L[:,:3,3,None])[:,:,0]*end[:,None];rot=q*end[:,None]
    reach(x,g,side,delta,W[:,:3,:3]@Rotation.from_rotvec(rot).as_matrix())
    for joint in ('Upperarm','Forearm','Hand'):
        j=names.index(side+'_'+joint);B=data['local'][:,j,:3,:3];q=Rotation.from_matrix(B.transpose(0,2,1)@x[:,j,:3,:3]).as_rotvec()
        sig=options.get('sigma',1.5);x[:,j,:3,:3]=B@Rotation.from_rotvec(gaussian_filter1d(q,sig,axis=0,mode='nearest')).as_matrix()
    old=cfg['refit']['contact_solver'];rec=dict(transition_options=options,contact_parent=str(src))
    write_task(row,src,cfg,data,x,np.load(m['worker'])['local'],[*old,rec],dict(wrist_delta_m=delta,rotation_delta_rad=rot))
for k in jobs:solve(k)
