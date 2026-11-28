"""Bound wrist acceleration and compensate normal motion at the native fingers' load-bearing skin patches."""
from finger_tracking import *
from support_test import run_one as support
from parts import audit_part
from scipy.ndimage import gaussian_filter1d
V='overnight_compliant_carry'
def smooth_path(p,limit):
    q=p.copy()
    # Alternating projections move adjacent wrist samples minimally to meet the acceleration bound.
    for step in range(70):
        for mod in (0,1,2):
            t=np.arange(1+mod,len(q)-1,3)
            v=q[t-1]-2*q[t]+q[t+1];ex=v*np.maximum(0,1-limit/np.maximum(1e-12,np.linalg.norm(v,axis=1)))[:,None]
            q[t-1]-=ex/6;q[t]+=ex/3;q[t+1]-=ex/6
    return q
def solve(k):
    if plan[k]['freeze']:return
    row=specs[k];versions=[]
    for f in (HERE/'scores').glob('*/'+k+'.json'):
        q=read(f);v=q['variant']
        if v==V or v=='overnight_drawer_press':continue
        a=max(q['world_accel_p99'].values())
        if a<=11.5 or not q.get('gate') or not any(w.get('object') for w in row['windows']):continue
        support_file=HERE/'wrench'/v/(k+'.json');bad=0
        if support_file.exists():
            ee=read(support_file)['events'];bad=sum(max(0,.85-e['stable'][0]/max(1,e['tested'])) for e in ee if 'stable' in e)
        versions.append((18*len(q['geometry_reasons'])+.25*q['miss']+4*bad+.06*a,v))
    if not versions:return
    parent=min(versions)[1];src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();g0=fk(x,prior['parents'],z['world_transform']);n=len(g0);geo=Geometry(run,dict(row['input'],key=k));hist={}
    for s,sk in skins.items():
        events=[e for e in row['windows'] if e['side'][0].upper()==s and e.get('object')]
        if not events:continue
        w=names.index(s+'_Hand');W=g0[:,w];orig=W[:,:3,3];acc=np.linalg.norm(np.diff(orig,n=2,axis=0),axis=1)
        if np.quantile(acc,.99)<=.011:continue
        dest=W.copy();dest[:,:3,3]=smooth_path(orig,.0105);patches={}
        for d in range(5):patches[d]=[[],[],[]]
        for e in events:
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));target=target_for(geo,e,z);mid=(a+b)//2
            for f in range(a,b):
                sc,M=target(f);P=sk.points(g0[f])*.001;PP=P@M[:3,:3].T+M[:3,3];total=np.concatenate(sk.tip);r=sc.compute_closest_points(tensor(PP[total]),nthreads=1);npad=r['primitive_normals'].numpy()@M[:3,:3];surf=r['points'].numpy();dist=np.linalg.norm(surf-PP[total],axis=1);i=0
                for d,pad in enumerate(sk.tip):
                    dd=dist[i:i+len(pad)];ii=np.argsort(dd)[:6];nr=npad[i+ii].copy();nn=np.linalg.norm(nr.sum(0));i+=len(pad)
                    if dd[ii].mean()>.0044 or nn<1.2:continue
                    patches[d][0].append(f);patches[d][1].append(pad[ii]);patches[d][2].append(nr.sum(0)/nn)
        realize(x,g0,s,dest);reference=x.copy();deltas={}
        for d,digit in enumerate(DIGITS):
            fs,ids,norm=patches[d]
            if not fs:continue
            fs,keep=np.unique(fs,return_index=True);ids=np.asarray(ids)[keep];norm=np.asarray(norm)[keep]
            js=[names.index(s+'_'+digit+str(j)) for j in (1,2,3)];dofs=[(js[0],0),(js[0],1),(js[0],2),(js[1],2),(js[2],2)];nd=len(dofs)
            goal=np.array([sk.points(g0[f])[ix].mean(0) for f,ix in zip(fs,ids)])*.001
            grad=diags([-np.ones(n-1),np.ones(n-1)],[0,1],shape=(n-1,n));rough=kron(grad.T@grad,eye(nd),format='csc');angle=np.zeros((n,nd));weight=.30*np.eye(3)[None]+.70*norm[:,:,None]*norm[:,None,:]
            for step in range(5):
                G=fk(x,prior['parents'],z['world_transform']);P=np.array([sk.points(G[f])[ix].mean(0) for f,ix in zip(fs,ids)])*.001;res=(goal-P)*1000;J=np.stack([np.cross(G[fs,bone,:3,ax],P-G[fs,bone,:3,3])*1000 for bone,ax in dofs],axis=-1)
                H=np.zeros((n,nd,nd));rhs=np.zeros((n,nd));JJ=J.transpose(0,2,1)@weight;H[fs]=JJ@J;rhs[fs]=(JJ@res[:,:,None])[:,:,0]
                A=block_diag(list(H),format='csc')+eye(n*nd,format='csc')*6+rough*125;rhs-=6*angle;inc=spsolve(A,rhs.ravel()-125*(rough@angle.ravel())).reshape(n,nd);angle=np.clip(angle+np.clip(inc,-.085,.085),-.32,.32)
                for j in js:
                    rv=np.zeros((n,3))
                    for i,(bone,ax) in enumerate(dofs):
                        if j==bone:rv[:,ax]=angle[:,i]
                    Q=reference[:,j,:3,:3]@R.from_rotvec(rv).as_matrix();rest=prior['rest'][j,:3,:3];vec=R.from_matrix(rest.T@Q).as_rotvec();mag=np.linalg.norm(vec,axis=1);vec*=np.minimum(1,np.deg2rad(limits(names[j])[0])/np.maximum(mag,1.e-9))[:,None]
                    x[:,j,:3,:3]=rest@R.from_rotvec(vec).as_matrix()
            deltas[digit]=dict(frames=len(fs),max_angle_deg=float(np.rad2deg(np.max(abs(angle)))))
        hist[s]=dict(wrist_correction_mm=np.linalg.norm(dest[:,:3,3]-orig,axis=1).max()*1000,pads=deltas,acceleration_bound_mm=10.5)
    if not hist:return
    out=folder/V/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x));(out/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),corrections=hist)))
    evaluate(k,V);assess((V,k));audit_part((k,V));support((k,V));q=summarize(k,V);print(k,parent,q['geometry_reasons'],q['world_accel_p99'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.carry-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    keys=sorted(plan,key=lambda k:0 if 'rubbish' in k or 'recovery_pick' in k else 1)
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,keys))
