"""Search continuous pad pressure against the unpowered hinge without changing the recorded door."""
from hinge_impedance import *
from scipy.ndimage import gaussian_filter1d
VERSION='overnight_hinge_sequence'
lookup=ctypes.CDLL(str(HERE/'hinge_patch_map.so')).patch_map
lookup.argtypes=[ptr,ptr,ctypes.c_int,ctypes.c_int,ptr,ptr,ctypes.c_int,ctypes.c_int,ptr,ptr,ctypes.c_int,ptr]
def beam(P,truth,a,b,fields,surf,w,angle_limit,history=65):
    n=len(P);p=P.shape;dt=1./360;I=.35*w*w/3;movers=abs(np.diff(truth))>np.deg2rad(.1);rate_ref=np.gradient(truth)*30;rad=np.pi/180
    lat,up=surf[0].grid;cfg=np.array([lat[0],up[0],1/np.diff(lat).mean(),1/np.diff(up).mean()]);dims=fields[0].shape
    opts=np.unique(np.r_[np.arange(-angle_limit,angle_limit+.05,.24),0.])*rad
    X=V=u=prev=cost=np.zeros(1);path=np.zeros((1,1))
    for f in range(1,n):
        op=opts if a-30<=f<=b+23 else np.array([0.]);m=len(op);old=np.repeat(u,m);new=np.tile(op,len(X));x=np.repeat(X,m);v=np.repeat(V,m);hits=np.zeros(len(v),bool);peak=np.zeros(len(v))
        lo=min((x-old).min(),(x-new).min())-rad*5;hi=max((x-old).max(),(x-new).max())+rad*5
        grid=np.linspace(lo,hi,max(32,int(np.ceil((hi-lo)/(.065*rad)))+1));field=np.empty((12,len(grid)));lookup(P[f-1],P[f],p[1],p[2],*fields,*dims,cfg,grid,len(grid),field)
        for h in range(12):
            tau=np.interp(x-old-(new-old)*(h+1)/12.,grid,field[h],left=0,right=0);hits|=abs(tau)>.002;peak=np.maximum(peak,abs(tau));v+=(tau-.026*v)*dt/I;v=np.sign(v)*np.maximum(0,abs(v)-.012*dt/I);x+=v*dt
        err=(x-truth[f])/rad;speed_error=(v-rate_ref[f])/rad
        rank=np.repeat(cost,m)+(.85 if f<b else 3)*err**2+.017*np.minimum(abs(speed_error),75)**2
        rank+=.9*(new/rad)**2+2.5*((new-old)/rad)**2+6*((new-2*old+np.repeat(prev,m))/rad)**2
        if f<=a:rank+=15*np.maximum(0,abs(err)-1.)**2
        if movers[f-1]:rank+=170*~hits
        key=np.stack([np.rint(err/.35),np.rint(v/(.035)),np.rint(new/(.35*rad))],1)
        order=np.argsort(rank);_,ix=np.unique(key[order],axis=0,return_index=True);take=order[np.sort(ix)[:history]];an=take//m;X=x[take];V=v[take];cost=rank[take];prev=u[an];u=new[take];path=np.c_[path[an],u]
    return path[np.argmin(cost)]
def task(k):
    e,truth,S,c,Q,surf,w,_=geometry(k);a,b=e['start'],e['end_exclusive'];side=e['side'][0].upper();sk=skins[side];wr=names.index(side+'_Hand');idx=np.stack([pad[np.linspace(0,len(pad)-1,36,dtype=int)] for pad in sk.tip]);fields=[np.ascontiguousarray(s.values,dtype=float) for s in surf];opts=[]
    for parent in ['overnight_hinge_faces','overnight_polish','overnight_hinge_impedance']:
        if not worker_path(k,parent).exists():continue
        src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];g=fk(x,prior['parents'],z['world_transform'])
        def points(y):
            Y=np.stack([sk.points(G)[idx]*.001 for G in y]);return np.ascontiguousarray(((Y@S[:,None,:3,:3].transpose(0,1,3,2)+S[:,None,None,:3,3])-c)@Q)
        P=points(g);W=g[:,wr];U=S@W;geo=Geometry(run,dict(specs[k]['input'],key=k));tar=target_for(geo,e,z)
        for limit in (2.4,5.0):
            shift=beam(P,truth,a,b,fields,surf,w,limit)
            for sigma in (0.55,1.25):
                theta=gaussian_filter1d(shift,sigma);rot=R.from_rotvec(theta[:,None]*Q[:,2]).as_matrix();T=U.copy();T[:,:3,:3]=rot@U[:,:3,:3];T[:,:3,3]=(rot@(U[:,:3,3]-c)[:,:,None])[:,:,0]+c
                y=x.copy();realize(y,g,side,np.linalg.solve(S,T));G=fk(y,prior['parents'],z['world_transform']);pp=points(G);nom=simulate(pp,surf,truth,a,b,w,.35,.012,True);scenes=0;missing=0;peak_depth=0.
                for f in np.unique(np.r_[np.linspace(max(a-10,0),min(b+10,len(x)-1),27,dtype=int),a,b-1]):
                    sc,M=tar(f);skin=sk.points(G[f]);p=skin*.001@M[:3,:3].T+M[:3,3];depth=-sc.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy().min()*1000;peak_depth=max(peak_depth,depth)
                    if a<=f<b:missing+=int(not contact(skin,sk,sc,M,'push')[1]);scenes+=int(depth>9)
                score=(int(not nom['passed'])+int(scenes>0)+int(missing>0),int(not nom['passed']),10*scenes+8*missing+max(0,peak_depth-2)+60*(1-nom['contact_fraction'])+nom['rmse_deg']+2*nom['precontact_peak_deg'])
                opts.append((score,parent,z,y,dict(angular_offsets_deg=np.rad2deg(theta).tolist(),limit_deg=limit,sigma=sigma,nominal=nom,sampled_depth_mm=peak_depth)))
        print(k,parent,min(opts,key=lambda t:t[0])[0],flush=True)
    score,parent,z,y,info=min(opts,key=lambda t:t[0]);dst=folder/VERSION/k;dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**dict(z,local=y));(dst/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha=sha(worker_path(k,parent)),worker_sha256=sha(dst/'worker.npz'),solver_sha=sha(__file__),map_sha=sha(HERE/'hinge_patch_map.cc'),recipe=info)))
    evaluate(k,VERSION);assess((VERSION,k));audit(k,VERSION);check(k,VERSION);print(k,summarize(k,VERSION)['geometry_reasons'],measure(k,VERSION),flush=True)
def safe_task(k):
    try:task(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe_task,['close_the_microwave_left_arm_part1','close_the_microwave_right_arm_part1','close_the_microwave_left_arm']))
