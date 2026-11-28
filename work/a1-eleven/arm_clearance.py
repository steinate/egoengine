"""Redistribute axial rotation along the Worker upper arm and forearm at an exact wrist target."""
from fit_surface import *
from grade import limits
from solver import schedule
def optimise(row,parent,opt):
    k=row['key'];v=row['recorded_view'];m=row['config']['views'][v]['input'];src=parent/'smooth'/k/'worker.npz'
    cfg=read(src.with_name('config.json'));z=dict(np.load(src));x=z['local'].copy()
    e=cfg['interaction_windows'][0];side=e['side'][0].upper()
    a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));n=len(x)
    sh,el,wr=[names.index(side+'_'+j) for j in ('Upperarm','Forearm','Hand')]
    g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr].copy()
    # Make a smooth precontact approach around the fixed shell, with a zero correction at contact.
    if 'microwave' in k:
        t=np.arange(n);w=np.clip(t/(a-1),0,1);s=w**3*(10+w*(-15+6*w))
        shape=(np.sin(w*np.pi)**2)[:,None]
        O=W[:,:3,:3].copy();P=W[:,:3,3].copy()
        P[:a]=(1-s[:a,None])*P[0]+s[:a,None]*P[a]+shape[:a]*np.asarray(opt['approach'])
        D=Rotation.from_matrix(O[0].T@O[a]).as_rotvec()
        O[:a]=O[0]@Rotation.from_rotvec(s[:a,None]*D).as_matrix()
        for d in ('Thumb','Index','Mid','Ring','Pinky'):
            for j in (1,2,3):
                h=names.index(side+'_'+d+str(j));old=x[:,h,:3,:3].copy()
                D=Rotation.from_matrix(old[0].T@old[a]).as_rotvec()
                x[:a,h,:3,:3]=old[0]@Rotation.from_rotvec(s[:a,None]*D).as_matrix()
        reach(x,g,side,P-W[:,:3,3],O)
    g=fk(x,prior['parents'],z['world_transform']);S,E,W=[g[:,j,:3,3] for j in (sh,el,wr)]
    U,F,H=[g[:,j,:3,:3] for j in (sh,el,wr)];lateral=unit(g[:,names.index('R_Upperarm'),:3,3]-g[:,names.index('L_Upperarm'),:3,3])*(1 if side=='R' else -1)
    B=g[:,prior['parents'][sh],:3,:3];axis=unit(W-S);zg=np.zeros(n);params=[zg.copy() for _ in range(3)]
    rest=prior['rest'][[sh,el,wr],:3,:3];lim=np.array([limits(names[j])[0] for j in (sh,el,wr)])
    def inv(M):return M.swapaxes(-1,-2)
    def rv(axis,deg):return Rotation.from_rotvec(axis*np.deg2rad(deg)[:,None]).as_matrix()
    def pose(params):
        swivel,ut,ft=params
        Q=rv(axis,swivel);E1=S+(Q@(E-S)[:,:,None])[:,:,0];u=rv(unit(E1-S),ut)@Q@U;f=rv(unit(W-E1),ft)@Q@F
        return E1,np.stack([inv(B)@u,inv(u)@f,inv(f)@H],1)
    def dp(cost,grid):
        penalty=.2*(grid[:,None]-grid[None,:])**2;trace=[];q=cost[0].copy()
        for t in cost[1:]:
            v=q[:,None]+penalty;i=np.argmin(v,0);trace.append(i);q=v[i,np.arange(len(grid))]+t
        ids=[q.argmin()]
        for i in trace[::-1]:ids.append(i[ids[-1]])
        return gaussian_filter1d(grid[np.array(ids[::-1])],3,mode='nearest')
    centre=(g[:,names.index('L_Upperarm'),:3,3]+g[:,names.index('R_Upperarm'),:3,3])*.5
    for j in (0,1,2,0,1,2):
        grid=np.arange(-90,91,5);loss=[]
        for deg in grid:
            args=list(params);args[j]=np.full(n,deg)
            e1,local=pose(args)
            rel=inv(rest)@local;angle=np.rad2deg(np.arccos(np.clip((np.trace(rel,axis1=2,axis2=3)-1)*.5,-1,1)))
            bend=np.maximum(0,-((e1-S-axis*((e1-S)*axis).sum(1)[:,None])*lateral).sum(1)-.003)*1000
            gap=(.15-((e1-centre)*lateral).sum(1)).clip(0)*1000
            c=9*np.sum((angle-lim+2).clip(0)**2,1)+.3*bend**2+.2*gap**2+.0009*deg**2
            loss.append(c)
        params[j]=dp(np.stack(loss,1),grid)
    offset=schedule(n,max(1,a-50),b) if 'tea' in k else np.ones(n)
    E1,local=pose([pp*offset for pp in params]);x[:,[sh,el,wr],:3,:3]=local
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[dict(solver='joint-limited exact-wrist arm swivel and axial twist',approach=opt.get('approach'),interval=[a,b])],{'swivel_upper_forearm_degrees':np.stack(params,1),'elbows_m':E1})
for k in jobs:optimise(next(r for r in rows if r['key']==k),run/read(root/'keys.json')[k],read(root/'options.json'))
