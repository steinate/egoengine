"""Reach the object from a steady stance with a bounded elbow, forearm and wrist."""
from cube_motion import *
from scipy.ndimage import gaussian_filter1d
def solve_arm(c,x,grip):
    base=x.copy();G=fk(base,parents,c.z['world_transform']);s=c.s;u,e,w=jids(s);cl=parents[u];root=0;N=len(x);f=np.arange(N)
    xyz,orient,b,shape=c.approach_path(x,G,grip);H=c.O@grip['M'];ori=signsafe(orient,float(os.getenv('CUBE_FILTER','2.8')))
    # Rotate about the pinched material, rather than about the wrist.
    pivot=-(grip['M'][:3,:3].T@grip['M'][:3,3]);xyz+=b[:,None]*(mv(orient,pivot)-mv(ori,pivot))
    x[:,c.ids,:3,:3]=shape
    forward=1 if s=='R' else -1;stand=G[:,u,:3,3].copy();steady=[forward*.19,-.534,1.155]
    stand=(1-b[:,None])*stand+b[:,None]*np.array(steady)
    def application(param):
        bend,roll,flex,dev=np.deg2rad(param.T)
        elbow=rest[e,:3,:3]@axisrot([1,0,0],bend)@axisrot(unit(rest[w,:3,3]),roll)
        wrist=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
        upper=ori@tr(wrist)@tr(elbow);E=xyz-mv(upper@elbow,rest[w,:3,3]);S=E-mv(upper,rest[e,:3,3])
        return upper,elbow,wrist,E,S
    def residual(param):
        U,el,wr,E,S=application(param);outward=(E[:,0]-S[:,0])*forward
        return np.c_[(S-stand)*[9,12,12],np.minimum(outward+.013,0)*10,np.maximum(E[:,2]-S[:,2]+.07,0)*10,(param-[85,0,2,0])*[.002,.002,.0025,.003]]
    lo=[32,-48.5,-28.8,-14];hi=[126,48.5,28.8,14];p=np.repeat([[81.,0.,0.,0.]],N,0)
    for _ in range(42):
        v=residual(p);J=np.stack([(residual(p+t*.07)-v)/.07 for t in np.eye(4)],2)
        dp=np.linalg.solve(tr(J)@J+.00018*np.eye(4),-tr(J)@v[:,:,None])[:,:,0]
        p=np.clip(p+dp.clip(-6,6),lo,hi);p=smooth(p,.9,axis=0,mode='nearest')
    p=smooth(p,5.,axis=0,mode='nearest');U,E,wr,_,S=application(p)
    for j,q in [(u,tr(G[:,cl,:3,:3])@U),(e,E),(w,wr)]:
        x[:,j,:3,:3]=qslerp(base[:,j,:3,:3],q,b[:,None])
    g=fk(x,parents,c.z['world_transform']);diff=(xyz-g[:,w,:3,3])*b[:,None]
    d=smooth(diff,4.,axis=0,mode='nearest');x[:,root,:3,3]+=d@c.z['world_transform'][:3,:3]
    x[:,cl,:3,3]+=mv(tr(G[:,parents[cl],:3,:3]),diff-d)
    return x
def run(k):
    c=Stack(k,'L');x=c.z['local'].astype(float)
    for s in 'LR':
        c=Stack(k,s);x=solve_arm(c,x,dict(np.load(c.out/(s+'-grip.npz'))))
    x=x.astype(c.z['local'].dtype);np.savez_compressed(c.out/'worker.npz',**dict(c.z,local=x));G=fk(x,parents,c.z['world_transform'])
    for s in 'LR':
        c=Stack(k,s);d,bad=limits(x,G,s);hit=np.flatnonzero(hits_all(G,c.sk));ii=np.arange(c.a,c.b);depth=-c.field.query(whole_skin(G[ii],c.sk),ii).min()*1000
        print(s,'depth',round(depth,1),'joints',[(k,v) for k,v in d.items() if v['frames']],'cross',hit[:12],len(hit),'rot',[(names[j],round(peakrot(x[:,j,:3,:3]),2)) for j in jids(s)],motion(G,x)[s],flush=True)
if __name__=='__main__':run(sys.argv[1])
