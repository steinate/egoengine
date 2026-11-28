"""Match orientation and velocity in the parcel frame before finger load transfers."""
from parcel_transition import *
def main(lift=0):
    v='parcel_landing' if lift==0 else 'parcel_landing_'+str(lift);src=folder/'parcel_corridor_95_4'/KEY;z=dict(np.load(src/'worker.npz'));x=z['local'].copy()
    g=fk(x,prior['parents'],z['world_transform']);w=names.index('L_Hand');goal=g[:,w].copy()
    obj=np.load(run/'a1-hoi-quality'/KEY/'objects/package_0/field.npz')['T'];rel=np.linalg.inv(obj)@goal;first=346;a=CONTACT
    A=rel[first,:3,:3];B=rel[a,:3,:3];t=np.arange(a-first)/(a-first)
    from scipy.interpolate import CubicHermiteSpline
    rv=R.from_matrix(A.T@B).as_rotvec();der=R.from_matrix(rel[first-1,:3,:3].T@A).as_rotvec()
    turn=CubicHermiteSpline([first,a],np.array([np.zeros(3),rv]),np.array([der,np.zeros(3)]))(np.arange(first,a))
    rel[first:a,:3,:3]=A@R.from_rotvec(turn).as_matrix()
    rel[first:a,:3,3]=CubicHermiteSpline([first,a],rel[[first,a],:3,3],[rel[first,:3,3]-rel[first-1,:3,3],np.zeros(3)])(np.arange(first,a))
    goal[first:a]=obj[first:a]@rel[first:a];goal[:,2,3]+=lift*.001*ease((np.arange(len(x))-339)/10)*(1-ease((np.arange(len(x))-352)/4));realize(x,g,'L',goal)
    dest=folder/v/KEY;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x));(dest/'config.json').write_text(json.dumps(dict(parent='parcel_corridor_95_4',interval=[first,a],approach_lift_mm=lift,solver_sha256=sha(__file__),worker_sha256=sha(dest/'worker.npz'))))
    qualify(KEY,v);review(KEY,v)
    from accept import check
    print(check(KEY,v),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(main,[4,8,13]))
