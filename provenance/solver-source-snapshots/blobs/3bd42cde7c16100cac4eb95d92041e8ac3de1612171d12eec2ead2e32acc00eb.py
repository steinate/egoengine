"""Fit the native Worker hand over a measured cuboid, using opposed palmar surface patches."""
from kettle_wrap import *
from scipy.spatial import ConvexHull
from free_load import old_archive
from itertools import product
rig=dict(rig)
class Cube:
    def __init__(self,k,s):
        self.key=k;self.s=s;self.p=dest/k;self.out=dest/'cube-grip'/k;self.out.mkdir(parents=True,exist_ok=True)
        self.z=dict(np.load(self.p/'worker.npz'));self.row=read(self.p/'task.json');self.fs=sources(self.row)
        self.j=next(i for i,e in enumerate(self.row['events']) if e['side']==s and e['object'].startswith('pick_object'))
        self.ev=self.row['events'][self.j];self.a=self.ev['start'];self.b=self.ev['end_exclusive'];self.field=self.fs[self.j];self.O=self.field.T
        self.probe=next((old_archive/'airborne').glob('*/'+k+'/'+str(self.j)+'/probe.npz'));z=np.load(self.probe);self.obj=z['obj_0'];self.half=np.ptp(self.obj,axis=0)*500;self.center=np.zeros(3)
        self.sk=sk=skins[s];self.ids=ids=finger_bones(s);self.w=w=jids(s)[2];g=fk(rest[None],parents,np.eye(4))[0];self.station=np.linalg.inv(g[w])@g
        self.palm,self.pads,self.area=pad_geometry(rig,sk,A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),s)
        v=sk.points(self.station);self.forward=unit(v[np.concatenate(sk.tip[1:])].mean(0)-v[self.palm].mean(0))
        altered=self.station.copy()
        for j in ids[1:].ravel():altered[j]=altered[parents[j]]@rest[j];altered[j,:3,:3]=altered[j,:3,:3]@axisrot([0,0,1 if s=='R' else -1],.16)
        self.down=unit((sk.points(altered)-v)[np.concatenate(sk.tip[1:])].mean(0))
        self.native=tr(basis(self.forward,self.down))
        self.chains=[[np.flatnonzero(sk.coeff[:,np.where(sk.bones==b)[0][0],3]>.67) for b in chain] for chain in ids]
        if os.getenv('A1_NATIVE_THUMB_HINGES')=='1':
            from thumb_constraints import NativeThumb
            from native_hand_self import palm_groups
            assert k not in read(dest/'affordance-review/human-approval.json')
            label='cuboid-hinge-prior' if os.getenv('A1_GRASP_PRIOR') else 'cuboid-hinge'
            if os.getenv('A1_SEGMENT_CLEARANCE')=='1':label+='-meshclear'
            self.out=dest/'affordance-review'/k/label;self.out.mkdir(parents=True,exist_ok=True)
            self.thumb_model=NativeThumb(self)
            faces,offset=palm_groups(s);self.palm_ids=np.unique(faces[offset[5]:offset[6]])
            distal=np.isin(sk.bones,ids[:,1:].ravel())
            self.distal_skin=np.flatnonzero(sk.coeff[:,distal,3].sum(1)>.45)
    def sd(self,v):
        F=self.field;c=(v*.001-F.lo)*F.scale;bound=np.clip(c,0,np.array(F.d.shape)-1)
        return map_coordinates(F.d,bound.T,order=1,mode='nearest')*1000+np.linalg.norm((c-bound)/F.scale,axis=1)*1000
    def shape(self,t):
        if hasattr(self,'thumb_model'):t=self.thumb_model.project(t)
        ids=self.ids;s=self.s;rel=rest.copy();rel[ids[0],:3,:3]=rest[ids[0],:3,:3]@mats(clipped(t[6:15].reshape(3,3),np.deg2rad([66,55 if hasattr(self,'thumb_model') else 53,63])[:,None]))
        Q=axisrot([0,0,1 if s=='R' else -1],np.deg2rad(t[15:27].reshape(4,3)));Q[:,0]=axisrot([1,0,0],np.deg2rad(t[27:]))@Q[:,0];rel[ids[1:],:3,:3]=rest[ids[1:],:3,:3]@Q
        B=self.station.copy()
        for j in ids.ravel():B[j]=B[parents[j]]@rel[j]
        return self.sk.points(B),rel[ids,:3,:3],B
    def fit(self,num):
        # Choose the accessible pair of near/far faces from the operator's approach.
        M=self.O[self.a];forward=M[:3,:3].T@np.array([.13*(-1 if self.s=='L' else 1),1.,0.]);axis=np.eye(3)[np.argmax(abs(forward[:2]))]*np.sign(forward[np.argmax(abs(forward[:2]))])
        across=unit(np.cross([0,0,1],axis));up=np.array([0.,0,1.]);seed=np.zeros(31)
        orig=np.load(self.p/'source.npz')['local'][self.a];seed[6:15]=matrot(tr(rest[self.ids[0],:3,:3])@orig[self.ids[0],:3,:3]).ravel();seed[15:27]=np.tile([36.,47.,25.],4);seed[27:]=[1,0,-2,-4]
        if os.getenv('A1_GRASP_PRIOR')=='native_pinch':
            prior=read(Path(__file__).with_name('native-pinch-prior.json'))
            assert prior['rest_sha256']==hashlib.sha256(rest.tobytes()).hexdigest()
            seed[6:15]=np.asarray(prior['sides'][self.s]['parameters'])[6:15]
        if hasattr(self,'thumb_model'):seed=self.thumb_model.project(seed)
        if num>=16:
            end_up=self.O[(self.a+self.b)//2,2,:3];q=([.48,.75,1.,.63][num%4] if self.key.endswith('left_right') else 0.)
            up=unit((1-q)*up+q*end_up);up=unit(up-axis*(up@axis));across=unit(np.cross(up,axis))
        tilt=[0.,.30,-.26,.12][num%4];ori=basis(unit(axis+across*tilt),-up)@self.native
        v0,_,_=self.shape(seed);v0=v0@ori.T
        width=abs(self.half@abs(axis));span=abs(self.half@abs(across));height=float((self.obj@up).max()*1000)
        cen=(v0[self.pads[0]].mean(0)+v0[self.pads[2]].mean(0))/2
        origin=-cen;origin[2]+=height*.14
        def pose(t):
            v,sh,B=self.shape(t);rot=mats(t[3:6])@ori;pos=origin+t[:3];return v@rot.T+pos,rot,pos,sh,B
        groups=[*self.pads,self.palm]
        p0=pose(seed)[0];order=np.sign((p0[self.pads[1]].mean(0)-p0[self.pads[-1]].mean(0))@across)
        targets=[-axis*width+across*(span*.20*order)+up*height*.05]
        for lat in [.70,.18,-.38,-.85]:targets.append(axis*width+across*(lat*span*order)+up*height*(.17 if lat<-.6 else .03))
        targets.append(-axis*((.52 if num>=4 else .15)*width)+up*height)
        normals=np.array([-axis,*([axis]*4),up]);target=np.array(targets)
        # Include only points on the intended face of the object's actual signed-distance field.
        for i,(pt,normal) in enumerate(zip(target,normals)):
            grid=pt+np.linspace(-14,8,89)[:,None]*normal;target[i]=grid[np.argmin(abs(self.sd(grid)))]-.9*normal
        bounds=(np.r_[[-65]*3,[-1.4]*3,[-1.35]*9,[3]*12,[-9.4]*4],np.r_[[65]*3,[1.4]*3,[1.35]*9,np.tile([67,82,59],4),[9.4]*4])
        def residual(t):
            v,rot,pos,sh,B=pose(t);patch=[]
            for j,grp in enumerate(groups):
                d=v[grp]-target[j];ix=np.argsort((d*d).sum(1))[:4];dd=d[ix];n=normals[j];wgt=(2.1 if j==5 and num>=4 else 1.3 if j==0 else 1.0 if j in (1,2) else .72 if j==3 else .35)
                patch.extend((dd@n+.25)*wgt);patch.extend(((dd.mean(0)-n*(dd.mean(0)@n))*.55*wgt).tolist())
            sd=self.sd(v);cent=np.array([[v[gp].mean(0) for gp in ch] for ch in self.chains]);cc=np.concatenate([cent,(cent[:,1:]+cent[:,:-1])/2],1)
            sep=[max(0,16-cdist(a,b).min()) for i,a in enumerate(cc) for b in cc[i+1:]]
            extra=[]
            if hasattr(self,'thumb_model'):
                native=self.sk.points(B);hull=ConvexHull(native[self.palm_ids]).equations
                signed=(native[self.distal_skin]@hull[:,:3].T+hull[:,3]).max(1)
                extra.extend(np.minimum(np.sort(signed)[:40]-.8,0)*15)
                extra.extend((t[9:15]-self.thumb_model.project(t)[9:15])*30)
                flex_difference=np.diff(t[15:27].reshape(4,3),axis=0)
                extra.extend((flex_difference*.32).ravel())
                extra.extend(np.maximum(abs(flex_difference)-12,0).ravel()*1.4)
                for digit in range(5):
                    for other in range(digit+1,5):
                        distance=cdist(v[self.sk.digit[digit][::4]],v[self.sk.digit[other][::4]])
                        extra.extend(np.minimum(np.sort(distance.ravel())[:4]-2.5,0)*4)
                if os.getenv('A1_SEGMENT_CLEARANCE')=='1':
                    from native_hand_self import opposing_segment_residual
                    extra.extend(opposing_segment_residual(native,self.sk,self.ids,all_digits=True)*25)
            return np.r_[patch,2.7*np.minimum(np.sort(sd)[:16]+1.8,0),sep,np.minimum((v@up).min()-(self.obj@up).min()*1000-.8,0)*4.,(t[6:15]-seed[6:15])*.7,(t[15:27]-seed[15:27])*.021,np.diff(t[15:27].reshape(4,3),axis=0).ravel()*.048,t[27:]*.07,t[3:6]*2,extra]
        start=np.load(self.out/(self.s+'-'+str(num%4)+'.npz'))['parameters'] if num>=4 else seed
        if num>=8:
            cf=dict(np.load(self.out/(self.s+'-'+str(4+num%4)+'.npz')))
            start=cf['parameters'].copy()
            # Solve wrist and finger contact jointly with bounded anatomical arms at four distinct heights.
            f=np.array([self.a,self.ev['gripper_close']+10,(self.a+self.b)//2,self.b-1])
            S=np.broadcast_to([(.19 if self.s=='R' else -.19),-.54,1.138],(len(f),3))
            u,e,w=jids(self.s);side=1 if self.s=='R' else -1;O=self.O[f]
            def combined(y):
                t=y[:31];p=y[31:].reshape(len(f),4);bend,roll,flex,dev=np.deg2rad(p.T)
                body_el=rest[e,:3,:3]@axisrot([1,0,0],bend)@axisrot(unit(rest[w,:3,3]),roll)
                wrist=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
                R=O[:,:3,:3]@mats(t[3:6])@ori
                P=mv(O[:,:3,:3],(origin+t[:3])*.001)+O[:,:3,3]
                U=R@tr(wrist)@tr(body_el);E=P-mv(U@body_el,rest[w,:3,3]);Sh=E-mv(U,rest[e,:3,3])
                return np.r_[residual(t),((Sh-S)*[160,190,190]).ravel(),np.minimum(side*(E[:,0]-Sh[:,0]),0)*130,
                             np.maximum(E[:,2]-Sh[:,2]+.085,0)*90,((p-[84,0,0,0])*.025).ravel()]
            bounds=(np.r_[bounds[0],np.tile([31,-47,-28,-13],len(f))],np.r_[bounds[1],np.tile([126,47,28,13],len(f))])
            start=np.r_[start,np.tile([85,(-30 if num<12 else 30),-2,2],len(f))]
            rr=least_squares(combined,np.clip(start,*bounds),bounds=bounds,max_nfev=120,ftol=.00006,diff_step=.0005,x_scale='jac')
            rr.x=rr.x[:31]
        else:
            rr=least_squares(residual,np.clip(start,*bounds),bounds=bounds,max_nfev=95,diff_step=.001,ftol=.0002,x_scale='jac')
        if hasattr(self,'thumb_model'):rr.x=self.thumb_model.project(rr.x)
        v,rot,pos,sh,B=pose(rr.x);H=np.eye(4);H[:3,:3]=rot;H[:3,3]=pos*.001
        sd=self.sd(v);patch=[(abs(sd[g])<2.5)&(abs((v[g]-t)@n)<3.7) for g,t,n in zip(groups,target,normals)]
        ar=np.array([self.area[g][mask].sum() for g,mask in zip(groups,patch)])
        hit=int(hits_all(B[None],self.sk)[0]);score=-rr.cost-2000*bool(hit)+np.minimum(ar,[85,55,55,44,25,60]).sum()*.2
        from native_hand_self import palm_hits
        extra={}
        if hasattr(self,'thumb_model'):
            from candidate_provenance import source_snapshot
            snapshot,sha=source_snapshot(dest/'affordance-review')
            extra['recipe_json']=json.dumps(dict(thumb_constraint=self.thumb_model.recipe(),source_snapshot=snapshot,source_snapshot_sha256=sha,task=self.key,side=self.s,event=self.j,status='static_candidate_not_accepted'))
        of=self.out/(self.s+'-'+str(num)+'.npz');np.savez_compressed(of,M=H,shape=sh,parameters=rr.x,targets=target,normals=normals,area=ar,depth=-sd.min(),hits=hit,palm_cross=int(palm_hits(B[None],self.sk)[0]),score=score,**extra)
        print(self.key,self.s,num,'areas',ar.round().tolist(),'depth',round(-sd.min(),1),'hits',hit,'score',round(score),flush=True)
if __name__=='__main__':
    c=Cube(sys.argv[1],sys.argv[2])
    for i in (range(16,24) if len(sys.argv)>3 and sys.argv[3]=='roll' else range(8,16) if len(sys.argv)>3 and sys.argv[3]=='arm' else range(4,8) if len(sys.argv)>3 else range(4)):c.fit(i)
