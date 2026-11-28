"""Opposed native pad patches for bread and cheese with coupled, bounded bimanual IK."""
from sequence_contact import *
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
sys.path.append(str(here.parent/'a1-conveyor-grip'))
from geometry import pad_geometry
key='pick_ham_sandwich_on_conveyor'
p=dest/key
out=dest/'sandwich-pinch';out.mkdir(exist_ok=True)
row=read(p/'task.json')
z=dict(np.load(p/'worker.npz'));source=dict(np.load(p/'source.npz'))
world=z['world_transform'];current=z['local']
G=fk(current,parents,world);reference=fk(source['local'],parents,world)
fields=sources(row)
recipe=read(A/'a1-slice-pinch/final/config.json')['slice_pinch']['events']
def fit_patch(j):
    e=row['events'][j];s=e['side'];a=e['start'];i=a+4;field=fields[j];F=field.T[i].astype(float);sk=skins[s];ids=finger_bones(s);w=jids(s)[2]
    support_name='bread_shelf_0' if s=='L' else 'cheese_plate_0'
    supp=Field(A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/support_name/'field.npz')
    n=np.array(next(q['thumb_face_normal'] for q in recipe if q['side']==s))
    old=reference[i];w0=old[w];patches=pad_geometry(rig,sk,A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),s)[1]
    seeds=sk.points(old);ref=(seeds-F[:3,3]*1000)@F[:3,:3]
    def sd(q):return field.query((q@F[:3,:3].T*.001+F[:3,3])[None],[i])[0]*1000
    selected=[];goals=[];signed=[]
    for d,pad in enumerate(patches):
        # Pick a small flesh patch that faced the intended surface in the hand-checked native pose.
        sign=1 if d==0 else -1;v=ref[pad];dist=sd(v);normal=(sd(v+.65*n)-sd(v-.65*n))/1.3
        order=np.argsort(abs(dist)+10*np.maximum(0,.6-sign*normal));sel=pad[order[:6]];selected.extend(sel)
        goals.extend(ref[sel]-sign*n*sd(ref[sel])[:,None]);signed.extend([sign]*len(sel))
    sel=np.array(selected);target=np.array(goals);sign=np.array(signed)
    lower=np.r_[[-45]*3,[-.7]*3,[-1.55]*9,[0]*12,[-9.8]*4]
    upper=np.r_[[45]*3,[.7]*3,[1.55]*9,np.stack((angular['MCP_max'],[85]*4,[65]*4),1).ravel()-.2,[9.8]*4]
    seed=current[i].astype(float);rot0=tr(rest[ids[0],:3,:3])@seed[ids[0],:3,:3];theta=np.clip(np.r_[np.zeros(6),matrot(rot0).ravel(),angles(current[i:i+1],rest,names,s).ravel(),np.zeros(4)],lower+1e-6,upper-1e-6)
    def pose(par):
        fingers=seed.copy();th=ids[0];fingers[th,:3,:3]=rest[th,:3,:3]@mats(clipped(par[6:15].reshape(3,3),np.deg2rad([67.8,54.8,64.8])[:,None]))
        long=ids[1:];flex=par[15:27].reshape(4,3);orient=axisrot([0,0,(1 if s=='R' else -1)],np.deg2rad(flex));orient[:,0]=axisrot([1,0,0],np.deg2rad(par[27:]))@orient[:,0]
        fingers[long,:3,:3]=rest[long,:3,:3]@orient
        # Express each distal bone in its own wrist frame before applying the fitted rigid pose.
        loc=np.tile(np.eye(4),(len(names),1,1))
        for joint in ids.ravel():loc[joint]=loc[parents[joint]]@fingers[joint]
        M=np.linalg.inv(F)@w0;M[:3,:3]=mats(par[3:6])@M[:3,:3];M[:3,3]+=par[:3]*.001
        v=sk.points(loc)@M[:3,:3].T+M[:3,3]*1000
        return v,M,fingers[ids,:3,:3]
    bone_clouds=[[np.flatnonzero(sk.coeff[:,np.where(sk.bones==b)[0][0],3]>.67) for b in bones] for bones in ids]
    def separation(v):
        centers=np.array([[v[group].mean(0) for group in chain] for chain in bone_clouds])
        pieces=np.concatenate([centers, (centers[:,:-1]+centers[:,1:])/2],axis=1)
        return np.array([max(0,14.-cdist(a,b).min()) for i,a in enumerate(pieces) for b in pieces[i+1:]])
    def residual(t):
        v,M,_=pose(t);dist=sd(v);delta=v[sel]-target;ax=delta@n
        support=supp.query((v@F[:3,:3].T*.001+F[:3,3])[None],[i])[0]*1000
        return np.r_[separation(v)*8,ax*.9,(delta-ax[:,None]*n).ravel()*.18,dist[sel]*.8,np.minimum(dist+.65,0)*4.5, np.sort(np.minimum(dist+1,0))[:8]*8,np.minimum(support+1,0)*1.5,(np.diff(t[15:27].reshape(4,3),axis=0)*.025).ravel(),t[:3]*.025,t[3:6]*1.1,(t[6:15]-theta[6:15])*.45,(t[15:]-theta[15:])*.008]
    initial=theta.copy()
    if (out/(s+'.npz')).exists():initial=np.load(out/(s+'.npz'))['parameters']
    def jacobian(t):
        step=np.r_[np.full(3,.035),np.full(12,.00045),np.full(16,.025)]
        base=residual(t)
        return np.column_stack([(residual(t+d)-base)/h for d,h in zip(np.diag(step),step)])
    rng=np.random.default_rng(1935+j+int(os.getenv("SANDWICH_SEED",0)))
    initial=np.clip(initial+rng.normal(0,1,len(initial))*float(os.getenv('SANDWICH_NOISE',0))*np.r_[[6]*3,[.15]*3,[.12]*9,[8]*12,[3]*4],lower+1e-5,upper-1e-5)
    ans=least_squares(residual,initial,jac=jacobian,x_scale='jac',bounds=(lower,upper),max_nfev=180,ftol=1e-7)
    v,M,shape=pose(ans.x)
    print(s,'fit cost',round(ans.cost,2),'min sd',sd(v).min(),'patch mean sd',sd(v[sel]).reshape(5,-1).mean(1),flush=True)
    np.savez(out/(s+'.npz'),M=M,shape=shape,indices=sel,normal=n,parameters=ans.x)
if __name__=='__main__':
    for j in range(2):fit_patch(j)

def follow_patches():
    x=current.astype(float);n=len(x);frames=np.arange(n);arm_data={};root=np.flatnonzero(parents<0)[0]
    for j,e in enumerate(row['events']):
        s=e['side'];a=e['start'];u,h,w=jids(s);ids=finger_bones(s)
        data=np.load(out/(s+'.npz'));goal=fields[j].T@data['M']
        approach=ease((frames-a+88)/88);close=ease((frames-a+40)/40)
        # Open the thumb/index web during approach, then close before object motion.
        fg=data['shape'];xf=qslerp(x[:,ids,:3,:3],fg,close[:,None,None,None]);x[:,ids,:3,:3]=xf
        wp=G[:,w,:3,3]+approach[:,None]*(goal[:,:3,3]-G[:,w,:3,3])
        wr=qslerp(G[:,w,:3,:3],goal[:,:3,:3],approach[:,None])
        ang=relative_angles(tr(rest[w,:3,:3])@current[:,w,:3,:3])
        bend=deg(np.arccos(np.clip((unit(G[:,h,:3,3]-G[:,u,:3,3])*unit(G[:,w,:3,3]-G[:,h,:3,3])).sum(1),-1,1)))
        roll=neutral_forearm(G,(u,h,w),s)
        arm_data[s]=(wp,wr,approach,ang,bend,roll)
    def solve_side(s,v):
        u,h,w=jids(s);wp,wr,weight,ang,bend,roll=arm_data[s];base=rest[h,:3,:3];D=unit(rest[w,:3,3])
        db,dt,df,dd=v.T
        elbow=base@axisrot([1,0,0],db)@base.T@current[:,h,:3,:3]@axisrot(D,dt)
        flex,dev,twist=np.deg2rad(ang).T;flex=flex+df;dev=dev+dd
        aim=np.stack([-np.sin(flex)*np.cos(dev),np.cos(flex)*np.cos(dev),np.sin(dev)],1);axis=np.cross([0,1.,0],aim)
        wrist=rest[w,:3,:3]@axisrot(unit(axis),np.arctan2(np.linalg.norm(axis,axis=1),aim[:,1]))@axisrot([0.,1.,0.],twist)
        U=wr@tr(wrist)@tr(elbow)
        shoulder=wp-mv(U,rest[h,:3,3])-mv(U@elbow,rest[w,:3,3])
        return shoulder-G[:,u,:3,3],U,elbow,wrist
    def bounds(s):
        _,_,_,ang,bend,roll=arm_data[s];orig=np.c_[bend,roll,ang[:,:2]]
        return np.deg2rad([30.1,-49.9,-29.9,-14.9]-orig),np.deg2rad([129.9,49.9,29.9,14.9]-orig)
    weight={s:arm_data[s][2] for s in 'LR'}
    shoulders={s:G[:,jids(s)[0],:3,3].astype(float) for s in 'LR'}
    baseline=shoulders['R']-shoulders['L']
    neutral={}
    for s in 'LR':
        _,_,load,ang,bend,roll=arm_data[s];vals=np.c_[bend,roll,ang[:,:2]]
        initial=np.deg2rad((np.array([85,0,5,0])-vals)*load[:,None])
        v=initial.copy();u,h,w=jids(s);side=1 if s=='R' else -1
        target=reference[:,u,:3,3].astype(float).copy()
        target[:,2]=1.16
        desired_elbow=target+np.array([side*.065,.075,-.19])
        def posture(q):
            shift,U,el,wr=solve_side(s,q);S=shoulders[s]+shift;E=S+mv(U,rest[h,:3,3])
            return np.c_[S-target,(E-desired_elbow)*.8,np.maximum(0,E[:,2]-S[:,2]+.085)*1.3]
        for _ in range(46):
            error=posture(v);jac=np.stack([(posture(v+.0005*ax)-error)/.0005 for ax in np.eye(4)],2)
            step=np.linalg.solve(tr(jac)@jac+np.eye(4)*.0008,-tr(jac)@error[:,:,None])[:,:,0]
            v=np.clip(v+np.clip(step,-.09,.09),*bounds(s))
        blend=(float(os.getenv('SANDWICH_STANCE','.6'))*(1-.86*ease((frames-838)/62)))[:,None]
        neutral[s]=initial*(1-blend)+blend*np.deg2rad(smooth(vals+deg(v),8,axis=0,mode='nearest')-vals)*load[:,None]
    vr={s:v.copy() for s,v in neutral.items()}
    # Two shoulders of a single upright torso must have the source span and source height difference.
    # Its yaw and translation remain free so both wrists can follow the two moving slices exactly.
    def residual(a,b):
        span=baseline+b-a
        return np.c_[np.linalg.norm(span[:,:2],axis=1)-np.linalg.norm(baseline[:,:2],axis=1),span[:,2]-baseline[:,2]]
    both=weight['L']*weight['R']
    for it in range(60):
        delta={s:solve_side(s,vr[s])[0] for s in 'LR'};err=residual(delta['L'],delta['R']);J=[]
        for s in 'LR':
            for axis in np.eye(4):
                d=solve_side(s,vr[s]+.0003*axis)[0]
                h=residual(d,delta['R']) if s=='L' else residual(delta['L'],d)
                J.append((h-err)/.0003)
        J=np.stack(J,axis=2)
        dx=-tr(J)@np.linalg.solve(J@tr(J)+np.eye(2)*.0001,err[:,:,None])
        for s,step in zip('LR',np.split(dx[:,:,0],2,axis=1)):
            vr[s]=np.clip(vr[s]+np.clip(step,-.05,.05)*both[:,None],*bounds(s))
    delta={};poses={}
    for s in 'LR':
        delta[s],*poses[s]=solve_side(s,vr[s])
    wanted=baseline+delta['R']-delta['L']
    yaw=np.arctan2(baseline[:,0]*wanted[:,1]-baseline[:,1]*wanted[:,0],(baseline[:,:2]*wanted[:,:2]).sum(1))
    yaw=np.unwrap(yaw)*both
    turn=axisrot([0,0,1],yaw);root_world=G[:,root,:3,3]
    wt={s:weight[s]**8 for s in 'LR'}
    correction=sum((shoulders[s]+delta[s]-root_world-mv(turn,shoulders[s]-root_world))*wt[s][:,None] for s in 'LR')/np.maximum(wt['L']+wt['R'],1e-9)[:,None]
    x[:,root,:3,3]+=correction@world[:3,:3]*np.maximum(weight['L'],weight['R'])[:,None]
    x[:,root,:3,:3]=world[:3,:3].T@turn@world[:3,:3]@current[:,root,:3,:3]
    for s in 'LR':
        U,el,wr=poses[s];u,h,w=jids(s);b=weight[s]
        for bone,q in [(u,tr(turn@G[:,parents[u],:3,:3])@U),(h,el),(w,wr)]:
            x[:,bone,:3,:3]=qslerp(current[:,bone,:3,:3],q,ease(np.minimum(1,b*2))[:,None])
    return x
def audit_save(x):
    g=fk(x,parents,world);mm=motion(g,x);outcomes={};rel=[]
    for j,e in enumerate(row['events']):
        s=e['side'];a=e['start'];ii=np.arange(a,e['end_exclusive']);w=jids(s)[2];F=fields[j].T[ii];W=np.linalg.inv(F)@g[ii,w]
        m,b=limits(x,g,s);ids=[*jids(s),*finger_bones(s).ravel()];rates={names[i]:round(peakrot(x[:,i,:3,:3]),3) for i in ids};outcomes[s]=dict(joints=m,bad=int(b.sum()),cross=int((hits_all(g,skins[s])!=0).sum()),peak_steps=rates,**mm[s])
        rel.append(float(np.max(np.linalg.norm(W[:,:3,3]-W[0,:3,3],axis=1))*1000));print(s,'bad',[(nm,metric) for nm,metric in m.items() if metric['frames']],'cross',outcomes[s]['cross'],'max wrist step',rates[s+'_Hand'],'all',max(rates.values()),'elbow',m['肘横移']['max'],'excursion',rel[-1],flush=True)
    ev=contacts(row,g,reference,fields);print('contact',ev,flush=True)
    frames=np.flatnonzero(paired(g)).tolist();np.savez_compressed(out/'worker.npz',**dict(z,local=x.astype(current.dtype)))
    sha=hashlib.sha256((out/'worker.npz').read_bytes()).hexdigest()
    cfg=dict(read(p/'analysis.json'),worker_sha256=sha,after=outcomes,contacts=ev,slice_opposition=dict(parent=read(p/'analysis.json')['worker_sha256'],hold_wrist_excursion_mm=rel,contacts='thumb pad and four distal finger pads on opposing food surfaces',approach_frames=88,closure_frames=40))
    (out/'analysis.json').write_text(json.dumps(cfg,ensure_ascii=False));(out/'bilateral.json').write_text(json.dumps(dict(worker_sha256=sha,frames=frames)))
if __name__=='__main__' and '--follow' in sys.argv:audit_save(follow_patches())
