"""Place a fixed pair of native finger pads on one tracked cloth edge with a supported stance."""
from cloth_pinch import *
from scipy.ndimage import gaussian_filter1d
def rest_relative(r,axis,a):return tr(r)@axisrot(axis,a)@r
class Fold:
    def __init__(self,k):
        self.k=k;self.p=dest/k;self.o=ROOT/k;self.o.mkdir(exist_ok=True)
        self.row=read(self.p/'task.json');normalize_events(self.row);self.z=dict(np.load(self.p/'worker.npz'));self.W=self.z['world_transform'];self.old=self.z['local'];self.n=len(self.old);self.f=np.arange(self.n)
        self.edge=dict(np.load(ROOT/(k+'-edges.npz')));self.hand={s:dict(np.load(ROOT/('pinch-'+s+'.npz'))) for s in 'LR'}
        self.top=float(self.edge['table'][0,2]);self.sample={}
    def stance(self,forward=0,height=0,across=0,lean=0):
        x=np.repeat(self.old[:1],self.n,axis=0).astype(float);g=fk(x[:1],parents,self.W)[0];sp=names.index('Waist');U=g[parents[sp],:3,:3]
        x[:,sp,:3,:3]=rest_relative(U,[0,1,0],np.deg2rad(29+lean))@x[:,sp,:3,:3]
        g=fk(x[:1],parents,self.W)[0];center=(g[jids('R')[0],:3,3]+g[jids('L')[0],:3,3])/2
        goal=np.array([(.465 if self.k=='fold_towels' else .55)+forward, -.045+across,.795+height])
        x[:,0,:3,3]+=(goal-center)@self.W[:3,:3]
        return x
    def tracks(self,s,G):
        h=self.hand[s];N=self.n;f=self.f;u,e,w=jids(s);S=G[:,u,:3,3]
        sign=1 if s=='L' else -1
        idle=np.repeat([[.50,sign*.24-.045,.49]],N,axis=0)
        edges=[];normal=np.tile([0.,0.,1.],(N,1));blend=np.zeros(N);offset=np.zeros((N,3));lift=np.zeros(N);normal_weight=np.zeros(N);keys=[]
        for j,ev in enumerate([ev for ev in self.row['events'] if ev['side']==s]):
            a,b=ev['start'],ev['end_exclusive'];label='_'+s+str(j);track=self.edge['point'+label];cl=f.clip(a,b-1);near=track[cl]
            # Close in the last part of approach, reach fabric before lift, then open at release.
            app=ease((f-a+79)/75);rel=ease((b+70-f)/69);v=app*rel
            bulge=.055*np.sin(np.pi*app)*rel+.052*np.sin(np.pi*rel)*app
            offset+=(near-idle)*v[:,None];lift+=bulge
            active=ease((f-a+41)/41)*ease((b+43-f)/43);blend=np.maximum(blend,active)
            P=self.edge['surface'+label];F=self.edge['faces'+label];a0=P[:,F[:,1]]-P[:,F[:,0]];a1=P[:,F[:,2]]-P[:,F[:,0]];nn=unit(np.cross(a0,a1).sum(1))
            # The plane normal is unsigned. Keep a continuous orientation along the material trajectory.
            if nn[a,2]<0:nn=-nn
            for i in range(a+1,b):
                if nn[i]@nn[i-1]<0:nn[i]*=-1
            nn=nn[cl];normal=unit(normal*(1-v[:,None])+nn*v[:,None]);normal_weight=np.maximum(v,normal_weight)
            keys.append((j,ev,label))
        goal=idle+offset;goal[:,2]+=lift
        for (_,first,first_label),(_,second,second_label) in zip(keys,keys[1:]):
            a=first['end_exclusive']-1;b=second['start'];jj=np.arange(a,b+1);v=ease((jj-a)/(b-a))
            goal[jj]=(1-v[:,None])*self.edge['point'+first_label][a]+v[:,None]*self.edge['point'+second_label][b]
            goal[jj,2]+=.048*np.sin(np.pi*v)
        return goal,blend,normal,keys
    def side(self,x,s,options):
        G=fk(x,parents,self.W);u,e,w=jids(s);S=G[:,u,:3,3];wmat=x[:,w,:3,:3];f=self.f;N=len(f);sk=skins[s];hand=self.hand[s];ids=finger_bones(s)
        goal,blend,normal,keys=self.tracks(s,G)
        # During transfer the other three fingers rest loosely against the palm. Open the index and thumb before contact.
        shape=hand['shape'].copy();relax=shape.copy();th=ids[0];relax[0]=qslerp(rest[th,:3,:3],shape[0],.65)
        relax[1]=rest[ids[1],:3,:3]@axisrot([0,0,1 if s=='R' else -1],np.deg2rad([21,32,17]))
        x[:,ids,:3,:3]=qslerp(np.broadcast_to(relax,(N,5,3,3,3)),shape,blend[:,None,None,None])
        # Rigid distal frames in native wrist coordinates. Their midpoint is the two-link effector.
        local=np.repeat(np.eye(4)[None,None],N,0).repeat(len(names),1)
        for i in ids.ravel():local[:,i]=local[:,parents[i]]@x[:,i]
        vtx=hand['vertices'];p=sk.coef[vtx]@local[:,sk.bones,:3,:].transpose(0,1,3,2).reshape(N,-1,3)
        mid=p.mean(1);pn=unit(p[:,0]-p[:,1]);full=whole_skin(local,sk)
        # Reduce only the optimization cloud; final diagnostics use the complete native skin.
        sample=np.unique(np.r_[np.arange(0,full.shape[1],7),*[a[::6] for a in sk.tip]]);cloud=full[:,sample]-mid[:,None]
        A0=rest[e,:3,3];B=rest[e,:3,:3];D=rest[w,:3,3];el_axis=unit(D)
        line=unit(goal-S);d=np.linalg.norm(goal-S,axis=1);P=unit(np.array([-.68,1 if s=='L' else -1,-.22]))
        P=unit(P-line*(P*line).sum(1)[:,None])
        a= B.T@A0
        itime=np.unique(np.r_[np.arange(0,N,5),N-1,*[v for _,ev,_ in keys for v in [ev['start'],ev['end_exclusive']-1]]])
        def predict(par,sample_pts=False,ii=None):
            if ii is None:ii=np.arange(N)
            roll,swivel,flex,dev=np.deg2rad(par.T)
            wrist=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
            twist=axisrot(el_axis,roll);vec=mv(twist,D+mv(wrist,mid[ii]))
            c=a[1]*vec[:,1]+a[2]*vec[:,2];st=a[2]*vec[:,1]-a[1]*vec[:,2]
            prod=(d[ii]*d[ii]-a@a-(vec*vec).sum(1))/2-a[0]*vec[:,0]
            theta=np.arctan2(st,c)+np.arccos(np.clip(prod/np.maximum(np.hypot(c,st),1e-8),-1,1))
            theta=np.clip(theta,np.deg2rad(33.),np.deg2rad(125.))
            E=B@axisrot([1,0,0],theta)@twist;end=A0+mv(E,D+mv(wrist,mid[ii]))
            pole=mv(axisrot(line[ii],swivel),P[ii]);U=basis(line[ii],pole)@tr(basis(unit(end),np.broadcast_to(A0,end.shape)))
            H=U@E@wrist
            pc=S[ii]+mv(U,end);el=S[ii]+mv(U,A0);WP=S[ii]+mv(U,A0+mv(E,D));nrm=mv(H,pn[ii])
            if not sample_pts:return U,E,wrist,pc,el,WP,nrm
            vv=cloud[ii]@tr(H)+pc[:,None]
            near_table=(vv[:,:,0]>.398)&(abs(vv[:,:,1])<.60)
            floor=np.where(near_table,vv[:,:,2]-self.top,1.).min(1)
            return pc,el,WP,nrm,floor
        seed=np.array(options);ii=itime;side=1 if s=='L' else -1
        def residual(par):
            pc,el,WP,nrm,fl=predict(par,True,ii)
            lifting=np.clip((goal[ii,2]-self.top-.014)/.055,0,1)*blend[ii]
            orient=np.maximum(0,.48-np.abs((nrm*normal[ii]).sum(1)))
            return np.c_[(pc-goal[ii])*260, np.minimum(fl-.002,0)*500, np.minimum(WP[:,2]-goal[ii,2]-.016,0)*46,
                         np.minimum(side*(el[:,1]-S[ii,1])+.008,0)*30,(el[:,2]-(S[ii,2]-.16))*7,
                         orient*lifting*1.9,(par-seed)*np.array([.009,.01,.032,.045])]
        lo=np.array([-48,-100,-22,-12]);hi=np.array([48,100,22,12])
        trials=np.array([[r,sw,f0,0.] for r in (-45,-20,5,32,46) for sw in (-94,-55,-15,25,64,95) for f0 in (-14,12)])
        errs=np.stack([np.sum(residual(np.tile(t,(len(ii),1)))**2,1) for t in trials],1)
        penalty=np.sum(((trials[:,None]-trials[None,:])*np.array([.12,.10,.12,.1]))**2,2)
        path=[];prev=errs[0].copy()
        for cost in errs[1:]:
            scores=prev[:,None]+penalty;parent=scores.argmin(0);path.append(parent);prev=scores[parent,np.arange(len(trials))]+cost
        sel=[prev.argmin()]
        for par0 in path[::-1]:sel.append(par0[sel[-1]])
        par=smooth(trials[sel[::-1]],1.8,axis=0,mode='nearest')
        for it in range(22):
            err=residual(par);J=np.stack([(residual(par+ax*.18)-err)/.18 for ax in np.eye(4)],2)
            step=np.linalg.solve(tr(J)@J+np.eye(4)*.00028,-tr(J)@err[:,:,None])[:,:,0]
            par=np.clip(par+np.clip(step,-4,4),lo,hi)
            par=smooth(par,.77,axis=0,mode='nearest')
        par=np.stack([np.interp(f,ii,v) for v in par.T],1)
        par=smooth(par,8.5,axis=0,mode='nearest')
        par[:,1]=smooth(par[:,1],17.,mode="nearest")
        U,E,wr,pc,el,WP,nrm=predict(par)
        np.savez_compressed(self.o/("optimizer-"+s+".npz"),params=par,predfloor=predict(par,True)[-1],goal=goal,mid=mid,rotation=U@E@wr)
        for i,q in [(u,tr(G[:,parents[u],:3,:3])@U),(e,E),(w,wr)]:x[:,i,:3,:3]=q
        return x
