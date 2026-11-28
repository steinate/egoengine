"""Solve backward from a fixed world-space grasp through the elbow and shoulder girdle."""
from axial import *

def solve_task(k):
    row=specs[k];v=os.environ.get('GRIP_CLAVICLE_SOURCE','axial');src=folder/v/k
    if not src.exists():return
    z=dict(np.load(src/'worker.npz'));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);n=len(x);recipe={}
    for side in 'LR':
        ids=[names.index(side+'_'+q) for q in ('Clavicle','Upperarm','Forearm','Hand')];cl,sh,el,wr=ids
        F,C,E,W=[g[:,i,:3,3] for i in ids];G,U,A,H=[g[:,i,:3,:3] for i in ids]
        parent=g[:,prior['parents'][cl],:3,:3];rest=prior['rest'][ids,:3,:3];lim=np.array([limits(names[i])[0] for i in ids])
        RV=R.from_matrix(rest[3].T@x[:,wr,:3,:3]).as_rotvec();m=np.linalg.norm(RV,axis=1);over=np.rad2deg(m)-lim[3]
        if over.max()<.2:continue
        clen=np.linalg.norm(C-F,axis=1);upper=np.linalg.norm(E-C,axis=1);forelocal=x[:,wr,:3,3]
        def vals(params):
            add,sw,ut=params
            theta=np.minimum(m,np.maximum(0,np.deg2rad(lim[3]-.5-add)))
            rel=rest[3]@R.from_rotvec(unit(RV)*theta[:,None]).as_matrix()
            af=H@rel.transpose(0,2,1);ee=W-(af@forelocal[:,:,None])[:,:,0];axis=unit(ee-F);span=np.linalg.norm(ee-F,axis=1)
            dis=np.clip(span,abs(upper-clen)+1e-6,upper+clen-1e-6);h=(clen**2-upper**2+dis**2)/(2*dis)
            perp=unit((C-F)-axis*((C-F)*axis).sum(1,keepdims=True))
            perp=(R.from_rotvec(axis*np.deg2rad(sw[:,None])).as_matrix()@perp[:,:,None])[:,:,0]
            cc=F+axis*h[:,None]+np.sqrt(np.maximum(0,clen**2-h**2))[:,None]*perp
            cf=turn(C-F,cc-F)@G;uf=R.from_rotvec(unit(ee-cc)*np.deg2rad(ut[:,None])).as_matrix()@turn(E-C,ee-cc)@U
            mats=np.stack([parent.transpose(0,2,1)@cf,cf.transpose(0,2,1)@uf,uf.transpose(0,2,1)@af,rel],1)
            err=np.rad2deg(R.from_matrix((rest.transpose(0,2,1)@mats).reshape(-1,3,3)).magnitude()).reshape(n,4)-lim
            cost=50*(np.maximum(0,err+.35)**2).sum(1)+5*((dis-span)*1000)**2+3*(np.maximum(0,np.linalg.norm(cc-C,axis=1)*1000-45))**2+.2*(np.linalg.norm(ee-E,axis=1)*100)**2+.003*sw**2+.002*ut**2+.001*add**2
            return mats,cost
        params=np.zeros((3,n))
        for sweep in range(2):
            for j,bins in [(0,[0,3,7,13,20,30,40]),(1,list(range(-45,46,5))),(2,list(range(-65,66,5)))]:
                costs=[];old=params[j].copy()
                for val in bins:
                    params[j]=np.full(n,val);costs.append(vals(params)[1])
                bins=np.array(bins);tr=.035*(bins[None]-bins[:,None])**2;cost=np.array(costs).T;col=cost[0];back=[]
                for c in cost[1:]:
                    m0=col[:,None]+tr;ii=m0.argmin(0);col=c+m0[ii,np.arange(len(bins))];back.append(ii)
                route=[int(col.argmin())]
                for ii in back[::-1]:route.append(int(ii[route[-1]]))
                params[j]=gaussian_filter1d(bins[route[::-1]].astype(float),1.)
        mats,_=vals(params);env=gaussian_filter1d(maximum_filter1d((over>-.5).astype(float),17),2)
        orig=x[:,ids,:3,:3];dr=R.from_matrix((orig.transpose(0,1,3,2)@mats).reshape(-1,3,3)).as_rotvec().reshape(n,4,3)
        x[:,ids,:3,:3]=orig@R.from_rotvec((env[:,None,None]*dr).reshape(-1,3)).as_matrix().reshape(mats.shape)
        recipe[side]=params.tolist()
    o=folder/os.environ.get('GRIP_CLAVICLE_OUTPUT','clavicle')/k;o.mkdir(parents=True,exist_ok=True);np.savez_compressed(o/'worker.npz',**dict(z,local=x));(o/'config.json').write_text(json.dumps(dict(parent=v,shoulder_parameters=recipe,source_sha256=sha(src/'worker.npz'),worker_sha256=sha(o/'worker.npz'),solver_sha256=sha(__file__))));print(k,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(solve_task,args))
