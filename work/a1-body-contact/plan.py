"""Optimize the unscaled native Worker arms and a fixed standing position, with keyed contact constraints."""
from body import *
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(run/'a1-idle-review'))
from relax import ten,ax,rotxyzv,build
from inspect_pose import table
from contact import skin_points
import torch
torch.set_num_threads(1)
def tp(x):return torch.tensor(x,dtype=torch.float32)
def extreme(V):
    dirs=np.array([[x,y,z] for x in (-1,0,1) for y in (-1,0,1) for z in (-1,0,1) if (x,y,z)!=(0,0,0)])
    return np.unique(np.r_[np.linspace(0,len(V)-1,40).astype(int),np.argmax(V@dirs.T,axis=0)])

def frame_model(h,g,loc,ids,frames,src):
    part=[]
    for M,j in zip(src,(ids[3],ids[2])):
        X=cloud(M,g[frames[len(frames)//2]])
        vv=extreme(X);S=M[vv]
        vals=np.stack([cloud(S,g[i]) for i in frames])
        G=g[frames,j]
        part.append(tp((vals-G[:,None,:3,3])@G[:,:3,:3]))
    return part

def optimize(k,attempt=0):
    original=reg/k/'worker.npz'
    d=dict(np.load(original));loc=d['local'];g=h.fk(loc,d['world_transform']);n=len(loc)
    contact_goal=g
    if attempt>=120:
        raw=dict(np.load(root/'digit-fits/93'/k/'worker.npz'));contact_goal=h.fk(raw['local'],raw['world_transform'])
        digits=[i for i,v in enumerate(h.names) if any(n in v for n in ('Thumb','Index','Mid','Ring','Pinky'))]
        loc[:,digits]=raw['local'][:,digits];g=h.fk(loc,d['world_transform'])
    cfg=read(reg/k/'config.json');idle=cfg['idle_arm_solution']['sides']
    before=read(root/'before'/(k+'.json'));shape_data=shape();levels,support,ch=shape_data;M=meshes()
    glob=cfg['views'][cfg['default_view']]['input'];TBL=table(glob)
    cams=[dict(np.load(reg/k/'views'/v/'extrinsics.npz')) for v,x in cfg['views'].items() if v=='eyes' or (v=='tasks' and not x['input'].get('full_body'))]
    arms={};step=2 if attempt<2 else 1
    fi=np.unique(np.r_[np.arange(0,n,step),n-1]);ns=len(fi)
    previous=attempt-1 if attempt<=2 else min((j for j in range(attempt) if (root/'candidates'/str(j)/k/'check.json').exists()),key=lambda j:(lambda q:q['peak']+max(v['hold_max'] for v in q['sides'].values())+max(0,q['local_excess'])*3)(read(root/'candidates'/str(j)/k/'check.json')))
    if attempt>=30:
        def rank(j):
            v=read(root/'candidates'/str(j)/k/'check.json');sides=v['sides'].values()
            return v['peak']+4*max(0,v['local_excess'])+sum(max(0,x['twist']-89)+x['hold_max']+2*x['new_table_mm'] for x in sides)
        previous=min((j for j in [0,1,2,3,12,20,30,31] if j<attempt and (root/'candidates'/str(j)/k/'check.json').exists()),key=rank)
    if attempt>=60:
        previous=41 if k=='sort_the_rubbish_1l2r' else 30
    if attempt>=110:
        previous={110:90,111:88,115:112,116:90}.get(attempt,30)
    warm_path=root/'candidates'/str(previous)/k/'worker.npz'
    if attempt>=120:warm_path=root/'final'/k/'worker.npz'
    warm=dict(np.load(warm_path)) if attempt and warm_path.exists() else None
    chest=g[fi,h.idx('Spine02')];chestMat=tp(chest[:,:3,:3]@ch.T);center=tp(chest[:,None,:3,3])
    torso_support=tp(support);N=tp(normals)
    across=g[0,h.idx('R_Clavicle'),:3,3]-g[0,h.idx('L_Clavicle'),:3,3];across[2]=0;across/=np.linalg.norm(across)
    forward=np.cross([0,0,1.],across)
    shift=torch.nn.Parameter(tp([0.,-.025]))
    basis=tp(np.stack([across,forward]))
    if warm:
        delta0=warm['world_transform'][:3,3]-d['world_transform'][:3,3]
        shift.data=tp([across@delta0,forward@delta0])
    vertical=torch.nn.Parameter(tp(0.))
    yaw=torch.nn.Parameter(tp(0.))
    pivot=tp(g[0,h.idx('Hip'),:3,3]); unit_z=tp([0.,0.,1.])
    if warm and attempt>=3:
        yawdelta=warm['world_transform'][:3,:3]@np.linalg.inv(d['world_transform'][:3,:3])
        initial_yaw=float(np.arctan2(yawdelta[1,0],yawdelta[0,0]));yaw.data=tp(initial_yaw)
        offset=(warm['world_transform'][:3,3]-g[0,h.idx('Hip'),:3,3])-(yawdelta@(d['world_transform'][:3,3]-g[0,h.idx('Hip'),:3,3]))
        shift.data=tp([offset@across,offset@forward]);vertical.data=tp(float(offset[2]))
    if 30<=attempt<60 and k.startswith('sort_the_rubbish'):
        # Separate the standing position from the near-side transport path.
        shift.data[1]-=.11
    if attempt>=60 and k=='sort_the_rubbish_1l2r':shift.data[0]+=(.04 if attempt==60 else -.05)
    pars=[shift,vertical,yaw] if attempt>=3 else [shift];dt=tp(np.diff(fi)); lag=max(1,round(15/step))
    if TBL:
        eq,top=TBL;tableplanes=tp(np.vstack([np.c_[eq[:,:2],np.zeros(len(eq)),eq[:,2]],[0,0,1,-top]]))
    for s in 'LR':
        ix,_=arm(h,loc,g,s);q0=params(h,loc,ix);P=torch.nn.Parameter(tp(q0[fi]));pars.append(P)
        hold=np.zeros(n,bool);park=np.zeros(n,bool)
        for b,z in idle[s]['contacts']:hold[b:z]=True
        for b,z in idle[s]['parked']:park[b:z]=True
        basisParts=frame_model(h,g,loc,ix,fi,[M[s+'hand'],M[s+'forearm']])
        # Additional skin probes at the elbow/forearm interpolation seam.
        bone=h.rest[ix[2],:3,3];bone=bone/np.linalg.norm(bone)
        arms[s]=dict(ids=ix,p=P,seed=tp(q0[fi]),q0=q0,par=tp(g[fi,h.parents[ix[0]]]),links=tp(loc[fi][:,ix][:,:,:3,3]),rest=tp(h.rest[ix,:3,:3]),parts=basisParts,hold=tp(hold[fi]),park=tp(park[fi]),target=tp(contact_goal[fi,ix[3],:3,:]),axis=tp(bone),holdall=hold,parkall=park)
        a=arms[s]
        if attempt>=120:
            a['glide']=torch.nn.Parameter(tp(np.zeros((ns,3))))
            pars.append(a['glide'])
        if warm:P.data=tp(params(h,warm['local'],ix)[fi])
        if attempt:
            groups=np.full(len(h.names),4)
            for j,parent in enumerate(h.parents):
                if j in ix:groups[j]=ix.index(j)
                elif parent>=0:groups[j]=groups[parent]
            mats2=[]
            warmG=h.fk(warm['local'],warm['world_transform']) if warm else g
            for part in ('hand','forearm'):
                skin=M[s+part];xs=list(extreme(cloud(skin,g[n//2])))
                for i in range(0,n,6):
                    V=chest_coords(cloud(skin,warmG[i]),warmG[i],ch)
                    c=clearance(V,shape_data);xs.append(int(c.argmin()))
                mats2.append(skin[np.unique(xs)])
            L=sparse.vstack(mats2).tocsr()
            X=g[fi,:,:3,:].transpose(0,1,3,2).reshape(ns,-1,3);co=[]
            for bi in range(5):
                cols=np.repeat(groups==bi,4);S=L[:,cols]
                Y=(S@X[:,cols].transpose(1,0,2).reshape(sum(cols),-1)).reshape(L.shape[0],ns,3).transpose(1,0,2)
                if bi==4:a['const']=tp(Y);continue
                mass=np.asarray(S[:,3::4].sum(1)).ravel()
                B=g[fi,ix[bi]];V=(Y-B[:,None,:3,3]*mass[None,:,None])@B[:,:3,:3]
                co.append(np.concatenate([V,np.broadcast_to(mass[None,:,None],(ns,len(mass),1))],2))
            a['coeff']=tp(np.stack(co,1))
        if TBL:
            origpoints=torch.cat([x@tp(g[fi,j,:3,:3]).transpose(1,2)+tp(g[fi,None,j,:3,3]) for x,j in zip(basisParts,[ix[3],ix[2]])],1)
            a['tabfloor']=torch.clamp_max((origpoints@tableplanes[:,:3].T+tableplanes[:,3]).amax(-1).amin(-1),0)
    opt=torch.optim.Adam(pars,lr=.004 if attempt else .014)
    def iterate(iteration):
        delta=shift@basis+vertical*unit_z
        yawR=ax(yaw.reshape(1),2)[0]
        loss=(shift.square().sum()*ns*.055)+torch.relu(shift.abs()-.26).square().sum()*180*ns
        loss+=ns*(vertical.square()*.12+yaw.square()*.009+torch.relu(yaw.abs()-.56).square()*100+torch.relu(vertical.abs()-.10).square()*90)
        for s,a in arms.items():
            q=torch.maximum(tp(lo),torch.minimum(tp(hi),a['p']))
            B=build(q,a['par'],a['links'],a['rest'])
            if 'glide' in a:
                glide=a['glide'];B=torch.cat([B[:,:,:,:3],B[:,:,:,3:]+glide[:,None,:,None]],-1)
                loss+=torch.relu(glide.norm(dim=1)-.018).square().sum()*9e6+glide.square().sum()*45
                loss+=(glide[1:]-glide[:-1]).square().sum()*2e4
            R=B[:,:,:,:3];p=B[:,:,:,3]+delta
            P=torch.cat([v@R[:,j].transpose(1,2)+p[:,j,None] for v,j in zip(a['parts'],[3,2])],1)
            if 'coeff' in a:P=(a['coeff']@B.transpose(-1,-2)).sum(1)+a['const']+delta
            local=(P-center-delta)@chestMat
            if attempt>=3:
                P=(P-delta-pivot)@yawR.T+pivot+delta
                p=(p-delta-pivot)@yawR.T+pivot+delta
                R=yawR@R
            z=local[:,:,2]
            f=((z-levels[0])/(levels[1]-levels[0])).clamp(0,len(levels)-1.00001);j=f.long();u=(f-j)[:,:,None]
            bound=torso_support[j]*(1-u)+torso_support[j+1]*u
            gap=torch.maximum((local[:,:,:2]@N.T-bound).amax(-1),torch.maximum(levels[0]-z,z-levels[-1]))
            bad=torch.relu((.011 if attempt==0 else .016)-gap)
            if attempt>=30:
                loss+=bad.amax(1).square().sum()*38000
                if k.startswith('sort_the_rubbish'):
                    elbow=B[:,2,:,3];spine=center[:,0];lat=((elbow-spine)@tp(across))*(1 if s=='R' else -1)
                    loss+=torch.relu(.15-lat).square().sum()*420
            loss+=bad.amax(1).square().sum()*3200+bad.square().mean(1).sum()*350
            hold=a['hold'];park=a['park'];dp=p[:,3]-a['target'][:,:,3];dr=R[:,3]-a['target'][:,:,:3]
            phase=(hold*1.0+(1-hold)*(1-park)*.012)
            factor=min(1,iteration/240)
            loss+=(dp.square().sum(1)*phase).sum()*(1000+factor*(70000 if attempt else 20000))
            if attempt>=60:
                loss+=hold.mul(dp.square().sum(1)).sum()*300000+hold.mul(dr.square().sum((1,2))).sum()*22000
            loss+=(dr.square().sum((1,2))*phase).sum()*(1+factor*(450 if attempt else 45))
            loss+=((q-a['seed']).square().sum(1)*(.035+park*.2)).sum()
            if 110<=attempt<120 and s=='L':
                for C in cams:
                    origin=tp(C['T_world_from_camera_usd'][fi,:3,3])
                    for start,end in [(p[:,1],p[:,2]),(p[:,2],p[:,3])]:
                        vec=end-start
                        t=((origin-start)*vec).sum(1)/torch.clamp(vec.square().sum(1),min=1e-6)
                        dist=(origin-start-vec*t.clamp(0,1)[:,None]).norm(dim=1)
                        loss+=torch.relu(.108-dist).square().sum()*155000
                    if attempt>=115:
                        wrist=p[:,3];elbow=p[:,2];ray=wrist-origin
                        active=torch.clamp((.47-ray.norm(dim=1))/.19,0,1)
                        for alpha in (0.,.3,.55,.72):
                            probe=elbow*(1-alpha)+alpha*wrist
                            u=((probe-origin)*ray).sum(1)/torch.clamp(ray.square().sum(1),min=1e-7)
                            closest=origin+u.clamp(.04,.9)[:,None]*ray
                            radius=.082 if alpha<.4 else (.06 if alpha<.7 else .038)
                            loss+=(active*torch.relu(radius-(probe-closest).norm(dim=1)).square()).sum()*120000
                        loss+=(active*torch.relu(elbow[:,2]-wrist[:,2]+.058).square()).sum()*(21000 if attempt==115 else 75000)
            if TBL:
                dist=(P@tableplanes[:,:3].T+tableplanes[:,3]).amax(-1).amin(-1)
                if attempt>=30:loss+=torch.relu(a['tabfloor']+.006-dist).square().sum()*40000
                loss+=torch.relu(a['tabfloor']+.002-dist).square().sum()*2400
            for c in cams:
                T=tp(c['T_camera_cv_from_world'][fi]);fx,fy,cx,cy=tp(c['K_fx_fy_cx_cy'][fi]).T
                X=P@T[:,:3,:3].transpose(1,2)+T[:,None,:3,3];xx,yy,zz=X.unbind(-1)
                planes=torch.stack([xx+cx[:,None]/fx[:,None]*zz,(640-cx[:,None])/fx[:,None]*zz-xx,yy+cy[:,None]/fy[:,None]*zz,(360-cy[:,None])/fy[:,None]*zz-yy,zz-.015],-1)
                worst=planes.amax(1).amin(-1)
                loss+=(torch.relu(worst+.009).square()*park).sum()*3300
            qs=(q[1:]-q[:-1])/dt[:,None];loss+=qs.square().sum()*.8+(qs[1:]-qs[:-1]).square().sum()*25
            ang=q[:,2:5].norm(dim=1);tw=2*torch.atan2((q[:,2:5]@a['axis'])*torch.sinc(ang/(2*np.pi))*.5,torch.cos(ang*.5))
            loss+=torch.relu(tw.abs()-1.559).square().sum()*120+torch.relu(ang-2.691).square().sum()*100
            rel=[ax(q[:,0],0)@ax(q[:,1],2),rotxyzv(q[:,2:5]),ax(q[:,5],0)@ax(q[:,6],1),ax(q[:,7],1)@ax(q[:,8],0)@ax(q[:,9],2),R[:,3]]
            for rr,joint in zip(rel,[*a['ids'],-1]):
                if attempt>=30 and joint!=-1:
                    limit=np.deg2rad(h.cap[joint,0]-.3);angle=torch.linalg.matrix_norm(rr-torch.eye(3));loss+=torch.relu(angle-2*np.sqrt(2)*np.sin(limit/2)).square().sum()*25000
                    loss+=torch.relu(tw.abs()-1.551).square().sum()*2800
                speeds=(7,72) if joint==-1 else h.cap[joint,1:]
                for off,span_deg in ((1,speeds[0]),(lag,speeds[1])):
                    days=tp(fi[off:]-fi[:-off]);rate=torch.linalg.matrix_norm(rr[off:]-rr[:-off])*(1 if off==1 else 15)/days
                    loss+=torch.relu(rate-2*np.sqrt(2)*np.sin(np.deg2rad(span_deg*.94)/2)).square().sum()*((350 if off>1 else 5000) if attempt else (130 if off>1 else 900))
        return loss
    for it in range((1000 if attempt>=30 else (540 if attempt<2 else 750))):
        if it==280:opt.param_groups[0]['lr']=.0015 if attempt else .005
        if it==430:opt.param_groups[0]['lr']=.0006 if attempt else .0018
        opt.zero_grad();loss=iterate(it);loss.backward();opt.step()
        with torch.no_grad():
            for a in arms.values():a['p'].clamp_(tp(lo),tp(hi))
    dst=root/'candidates'/str(attempt)/k;dst.mkdir(parents=True,exist_ok=True)
    delta=(shift@basis).detach().numpy();d['world_transform']=d['world_transform'].copy();d['world_transform'][:3,3]+=delta
    if attempt>=3:
        rz=Rotation.from_rotvec([0.,0.,float(yaw.detach())]).as_matrix()
        pivot_np=pivot.numpy()
        d['world_transform'][:3,:3]=rz@d['world_transform'][:3,:3]
        d['world_transform'][:3,3]=rz@(d['world_transform'][:3,3]-delta-pivot_np)+pivot_np+delta+float(vertical.detach())*unit_z.numpy()
    for s,a in arms.items():
        corr=a['p'].detach().numpy()-a['seed'].numpy()
        q=a['q0']+np.stack([np.interp(np.arange(n),fi,x) for x in corr.T],1)
        if 'glide' in a:
            j=a['ids'][0];shift_arm=a['glide'].detach().numpy()
            loc[:,j,:3,3]+=(g[:,h.parents[j],:3,:3].transpose(0,2,1)@shift_arm[:,:,None])[:,:,0]
        loc[:,a['ids'],:3,:3]=h.rest[a['ids'],:3,:3]@mats(np.clip(q,lo,hi))
    if 3<=attempt<30:
        from polish_contact import polish
        polish(k,d,arms,g,h,n)
    np.savez_compressed(dst/'worker.npz',**d)
    write(dst/'solver.json',dict(stance_delta_m=(delta+float(vertical.detach())*unit_z.numpy()).tolist(),yaw_deg=float(yaw.detach())*180/np.pi,seed=hashlib.sha256(original.read_bytes()).hexdigest(),steps=it+1,stride=step,object_grip_template=93 if attempt>=120 else None))
    inspect(k,dst/'worker.npz','audits/'+str(attempt))
    from validate import check
    check(k,dst,attempt)
if __name__=='__main__':optimize(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 0)
