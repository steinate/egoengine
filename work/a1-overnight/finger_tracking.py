"""Smooth the reaching wrist while articulating each native digit to retain measured material contacts."""
from qualification import *
from lock import realize,R
from grade import limits
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import block_diag,diags,kron,eye
from scipy.sparse.linalg import spsolve
from concurrent.futures import ProcessPoolExecutor
V='overnight_finger_track'
def derive(k,v,level):
    row=specs[k];z=dict(np.load(worker_path(k,v)));x=z['local'].copy();gs=fk(x,prior['parents'],z['world_transform']);n=len(x);geo=Geometry(run,dict(row['input'],key=k));hist={}
    for s,sk in skins.items():
        evs=[(j,e) for j,e in enumerate(row['windows']) if e['side'][0].upper()==s]
        if not evs:continue
        w=names.index(s+'_Hand');W=gs[:,w];dest=W.copy();dp=gaussian_filter1d(W[:,:3,3],2.8,axis=0,mode='nearest')-W[:,:3,3]
        # Small relative excursions allow the wrist and fingers to share measured object acceleration.
        held=np.zeros(n,bool);target=np.zeros((n,5,3));weights=np.zeros((n,5));trees={}
        for j,e in evs:
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));held[a:b]=True;trees[j]=target_for(geo,e,z)
            for f in range(a,b):
                sc,M=trees[j](f);P=sk.points(gs[f])*.001;ids=np.concatenate(sk.tip);local=P[ids]@M[:3,:3].T+M[:3,3];c=sc.compute_closest_points(tensor(local),nthreads=1)['points'].numpy();dist=np.linalg.norm(local-c,axis=1);start=0
                for d,pad in enumerate(sk.tip):
                    length=len(pad);D=dist[start:start+length];i=np.argsort(D)[:8];start+=length
                    if D[i].mean()>.0065:continue
                    # Preserve the center of the measured pads in world space during the registered motion.
                    ww=np.clip(1.0-D[i].mean()/.012,.05,1.)
                    if ww>weights[f,d]:target[f,d]=P[pad].mean(0);weights[f,d]=ww
        mag=np.linalg.norm(dp,axis=1);strength=np.minimum(level,.006/np.maximum(1.e-9,mag));strength[~held]=1.
        dest[:,:3,3]+=dp*strength[:,None];realize(x,gs,s,dest);reference=x.copy();qxyz={}
        for d,digit in enumerate(DIGITS):
            active=weights[:,d];good=active>0
            if not good.any():continue
            ids=np.array([names.index(s+'_'+digit+str(t)) for t in (1,2,3)]);dofs=[(ids[0],0),(ids[0],2),(ids[1],2),(ids[2],2)]
            angles=np.zeros((n,4));T=np.array([1.4,1.,1.,1.]);N=n*4
            grad=diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n),format='csr')
            rough=kron(grad.T@grad,eye(4),format='csc')
            # Three damped steps on the skinned pad, with temporal coupling of native flex and spread.
            for step in range(3):
                g=fk(x,prior['parents'],z['world_transform']);tip=np.stack([sk.points(G)[sk.tip[d]].mean(0)*.001 for G in g]);res=(target[:,d]-tip)*1000
                jac=np.stack([np.cross(g[:,bone,:3,axis],tip-g[:,bone,:3,3])*1000 for bone,axis in dofs],2)
                values=jac.transpose(0,2,1)@jac*active[:,None,None]
                rhs=np.einsum('fij,fi->fj',jac,res)*active[:,None]-9.*angles*T
                A=block_diag(list(values),format='csc')+diags(np.tile(9.*T,n))+150*rough
                inc=spsolve(A,rhs.ravel()-150*(rough@angles.ravel())).reshape(n,4);angles=np.clip(angles+np.clip(inc,-.12,.12),-.30,.30)
                for j in ids:
                    rv=np.zeros((n,3))
                    for i,(bone,ax) in enumerate(dofs):
                        if bone==j:rv[:,ax]=angles[:,i]
                    Q=reference[:,j,:3,:3]@R.from_rotvec(rv).as_matrix();rest=prior['rest'][j,:3,:3];vv=R.from_matrix(rest.T@Q).as_rotvec();norm=np.linalg.norm(vv,axis=1)
                    x[:,j,:3,:3]=rest@R.from_rotvec(vv*np.minimum(1,np.deg2rad(limits(names[j])[0]) /np.maximum(1.e-9,norm))[:,None]).as_matrix()
            qxyz[digit]=dict(active=int(good.sum()),max_deg=np.rad2deg(abs(angles)).max(0).tolist())
        hist[s]=dict(level=level,max_wrist_change_mm=float((mag*strength).max()*1000),digits=qxyz)
    return z,x,hist
def task(k):
    if plan[k]['freeze'] or plan[k]['variant'] in ('registered_drawer','outward_push','knob-brake-184--8.0'):return
    if any('vertex' in e for e in specs[k]['windows']):return
    vs=[v for v in [plan[k]['variant'],'overnight_solid','overnight_polish','overnight_material','overnight_contact','overnight_tail','overnight_handle_reach','overnight_trim','overnight_bounded_body','overnight_free_reach'] if (HERE/'scores'/v/(k+'.json')).exists()]
    opts=[]
    for v in vs:
        q=summarize(k,v);speed=max(q['world_accel_p99'].values());rel=max(e['relative_accel_p99'] or 0 for e in q['events'])
        if not q['geometry_reasons'] and (speed>12 or rel>8):opts.append((max(0,speed-12)+max(0,rel-8),v))
    if not opts:return
    v=min(opts)[1]
    if k.startswith(('hang_the_cup','watering_plants')):
        good=[(a,b) for a,b in opts if b in ('overnight_trim','overnight_handle_reach','overnight_solid')]
        if good:v=min(good)[1]
    z,x,hist=derive(k,v,.52);d=folder/V/k;d.mkdir(parents=True,exist_ok=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=v,parent_sha256=sha(worker_path(k,v)),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),recipe=hist)))
    evaluate(k,V);assess((V,k));q=summarize(k,V);print(k,q['geometry_reasons'],q['world_accel_p99'],flush=True)
def safe(k):
    try:task(k)
    except Exception:(HERE/(k+'.tracking-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,[k for k,r in plan.items() if not r['freeze']]))
