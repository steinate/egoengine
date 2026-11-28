"""Select a continuous elbow swivel using the skinned cuff and the measured torso envelope."""
from fit_surface import *
from metrics import models,chest,levels,edges,axes
def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views']['tasks']['input'];parent=run/read(root/'keys.json')[k];src=parent/'smooth'/k/'worker.npz';z=dict(np.load(src));x=z['local'].copy();cfg=read(src.with_name('config.json'));g=fk(x,prior['parents'],z['world_transform']);sh,el,wr,sp=[names.index(q) for q in ('L_Upperarm','L_Forearm','L_Hand','Spine02')]
    a=cfg['interaction_windows'][0]['start'];n=len(x);S,E,W=[g[:,j,:3,3] for j in (sh,el,wr)];ax=unit(W-S);angles=np.arange(-76,77,3.);mat=models['Lforearm'].tocsr();sample=np.linspace(0,a-1,26).astype(int);cost=np.zeros((len(sample),len(angles)))
    for ii,f in enumerate(sample):
        for j,ang in enumerate(angles):
            Q=Rotation.from_rotvec(np.deg2rad(ang)*ax[f]).as_matrix();G=g[f].copy()
            for bone in (sh,el):
                G[bone,:3,:3]=Q@G[bone,:3,:3];G[bone,:3,3]=S[f]+Q@(G[bone,:3,3]-S[f])
            V=(mat@G[:,:3,:].transpose(0,2,1).reshape(-1,3)-G[sp,:3,3])@G[sp,:3,:3]@chest.T
            near=(np.abs(V[:,0])<.30)&(np.abs(V[:,1])<.29)&(V[:,2]>=levels[0])&(V[:,2]<=levels[-1]);V=V[near];d=0.
            if len(V):
                t=((V[:,2]-levels[0])/(levels[1]-levels[0])).clip(0,len(levels)-1.000001);lo=t.astype(int);mix=(t-lo)[:,None]
                gaps=(1-mix)*edges[lo]+mix*edges[lo+1]-V[:,:2]@axes;d=max(0,np.minimum.reduce([gaps.min(1),V[:,2]-levels[0],levels[-1]-V[:,2]]).max()*1000)
            cost[ii,j]=1.7*max(0,d-9)**2+.022*ang**2
    cost[[0,-1]]+=angles**2*20;state=cost[0];trace=[];trans=.16*(angles[:,None]-angles[None])**2
    for c in cost[1:]:
        D=state[:,None]+trans;j=D.argmin(0);trace.append(j);state=c+D[j,np.arange(len(angles))]
    path=[state.argmin()]
    for j in trace[::-1]:path.append(j[path[-1]])
    angle=np.zeros(n);angle[:a]=gaussian_filter1d(np.interp(np.arange(a),sample,angles[path[::-1]]),2)
    Q=Rotation.from_rotvec(ax*np.deg2rad(angle[:,None])).as_matrix();U=Q@g[:,sh,:3,:3];F=Q@g[:,el,:3,:3]
    x[:,sh,:3,:3]=g[:,prior['parents'][sh],:3,:3].transpose(0,2,1)@U;x[:,el,:3,:3]=U.transpose(0,2,1)@F;x[:,wr,:3,:3]=F.transpose(0,2,1)@g[:,wr,:3,:3]
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[dict(solver='posed cuff against torso at an exact wrist target',last_approach=a-1,peak_swivel_deg=float(abs(angle).max()))],dict(elbow_degrees=angle))
for k in jobs:solve(k)
