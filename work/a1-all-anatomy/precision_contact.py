"""Fit a thumb/index pinch from episode-local geometry with coupled native long fingers."""
from cube_grip import *
from native_hand_self import palm_hits,palm_groups

def contact_patch_metrics(c,vertices,targets):
    """Measure actual surface normals; mere fingertip proximity is insufficient."""
    signed=c.sd(vertices);normals=[];errors=[]
    for pad,target in zip(c.pads,targets):
        close=vertices[pad[np.argsort(abs(signed[pad]))[:7]]]
        gradient=np.stack([(c.sd(close+.4*a)-c.sd(close-.4*a))/.8 for a in np.eye(3)],1)
        normals.append(unit(unit(gradient).mean(0)))
        errors.append(float(np.linalg.norm(close.mean(0)-target)))
    return dict(measured_contact_normals=np.array(normals),
                measured_normal_dot=float(np.dot(*normals[:2])),
                measured_target_error_mm=np.array(errors))

class Precision:
    def shape(self,t):
        return Cube.shape(self,self.thumb_model.project(t) if hasattr(self,'thumb_model') else t)
    def sd(self,vertices):
        if hasattr(self.field,'query_local'):return self.field.query_local(vertices*.001)*1000
        return Cube.sd(self,vertices)
    def __init__(self,key,event):
        self.event_index=int(event)
        self.key=key;self.p=dest/key;self.row=read(self.p/'task.json');self.ev=self.row['events'][event];self.s=self.ev['side'][0].upper();self.field=sources(self.row)[event];self.O=self.field.T
        if os.getenv('A1_FINE_CONTACT_FIELD')=='1':
            from contact_field import LocalContactField
            self.field=LocalContactField(self.field,dest/'affordance-review'/key/'fine-geometry/fine-field.npz')
        self.z=dict(np.load(self.p/'worker.npz'));self.a=self.ev['start'];self.b=self.ev['end_exclusive'];self.sk=skins[self.s];self.ids=finger_bones(self.s);self.w=jids(self.s)[2]
        G=fk(rest[None],parents,np.eye(4))[0];self.station=np.linalg.inv(G[self.w])@G
        self.palm,self.pads,self.area=pad_geometry(rig,self.sk,A/'a1-slender-grip/a1-slender-grip'/('skin-'+self.s+'.npz'),self.s)
        faces,offset=palm_groups(self.s)
        self.palm_ids=np.unique(faces[offset[5]:offset[6]])
        distal=np.isin(self.sk.bones,self.ids[:,1:].ravel())
        # Mixed-weight vertices at the thenar fold can intersect even when
        # high-confidence fingertip vertices are clear.
        self.distal_skin=np.flatnonzero(self.sk.coeff[:,distal,3].sum(1)>.45)
        if os.getenv('A1_NATIVE_THUMB_HINGES')=='1':
            from thumb_constraints import NativeThumb
            self.thumb_model=NativeThumb(self)
    def solve(self):
        from candidate_provenance import source_snapshot,file_receipt
        snapshot,snapshot_sha=source_snapshot(dest/'affordance-review')
        provenance=dict(source_snapshot=snapshot,source_snapshot_sha256=snapshot_sha,
                        worker=file_receipt(self.p/'worker.npz'),task=file_receipt(self.p/'task.json'),
                        camera=file_receipt(self.p/self.row['recorded_view']/'extrinsics.npz'),
                        object_transform_sha256=hashlib.sha256(self.O.tobytes()).hexdigest(),
                        native_rest_sha256=hashlib.sha256(rest.tobytes()).hexdigest())
        if hasattr(self.field,'refinement_path'):provenance['fine_field']=file_receipt(self.field.refinement_path)
        F=self.field;inside=np.argwhere(F.d<0);V=inside/F.scale+F.lo;center=np.median(V,axis=0);_,_,B=np.linalg.svd(V-center,full_matrices=False);long=B[0];proj=(V-center)@long
        # Search accessible cross-sections, rejecting blossom/head and tapered endpoints.
        g=fk(self.z['local'],parents,self.z['world_transform']);old=np.linalg.inv(self.O[self.a])@g[self.a,self.w]
        lateral_world=unit(np.median(g[:,jids('R')[0],:3,3]-g[:,jids('L')[0],:3,3],axis=0))
        aim=old[:3,3]-center
        up=self.O[self.a,:3,:3].T@np.array([0.,0.,1.])
        # Choose the reachable lateral sides of a shaft resting on a support.
        # Opposing the approach vector itself can put a finger UNDER the table.
        lateral=np.cross(long,up)
        axis=unit(lateral) if np.linalg.norm(lateral)>.25 else unit(aim-long*(aim@long))
        if axis@aim<0:axis=-axis
        if os.getenv('A1_OPPOSED_PAD_SWAP')=='1':axis=-axis
        floor=float((V@up).min());scan=[]
        for z in np.linspace(np.quantile(proj,.20),np.quantile(proj,.70),9):
            p=center+long*z;r=V[abs(proj-z)<.008]
            if len(r)<8:continue
            if os.getenv('A1_SECTION_RECENTER')=='1':
                # A global PCA centreline may run outside an asymmetric stem.
                # Re-estimate the material centre in each local cross-section.
                section_center=np.median(r,axis=0)
                p=section_center+long*((p-section_center)@long)
            rad=np.quantile(abs((r-p)@axis),.85)
            if not .001<rad<.025:continue
            scan.append((rad,p))
        if not scan:raise ValueError('No narrow material cross-section')
        chosen=[];seed=np.zeros(31);orig=self.z['local'][self.a];seed[6:15]=matrot(tr(rest[self.ids[0],:3,:3])@orig[self.ids[0],:3,:3]).ravel();seed[15:27]=np.tile([27,38,19],4);seed[27:]=[-2,0,1,2]
        prior_sha=None
        if os.getenv('A1_GRASP_PRIOR')=='native_pinch':
            prior_path=Path(__file__).with_name('native-pinch-prior.json');prior=read(prior_path)
            assert prior['rest_sha256']==hashlib.sha256(rest.tobytes()).hexdigest()
            seed=np.asarray(prior['sides'][self.s]['parameters']).copy()
            prior_sha=hashlib.sha256(prior_path.read_bytes()).hexdigest()
        if hasattr(self,'thumb_model'):seed=self.thumb_model.project(seed)
        stable_section=os.getenv('PRECISION_STABLE_SECTION')=='1'
        # A narrow shaft is not necessarily a stable place to carry the mass.
        # Prefer a section near the solid-volume centre, within the existing
        # accessible shaft range. Dynamic validation still decides feasibility.
        solid_center=V.mean(0)
        rank=(lambda t:abs((t[1]-solid_center)@long)+.1*t[0]) if stable_section else (lambda t:t[0])
        for radius,point in sorted(scan,key=rank)[:3]:
            rise=float(os.getenv('PRECISION_CONTACT_RISE','.30'))
            targets=[];normals=np.array([unit(axis+rise*up),unit(-axis+rise*up)])
            native=self.shape(seed)[0]
            ends=np.array([native[i].mean(0) for i in self.pads[:2]])
            between=unit(ends[0]-ends[1]);forward=ends.mean(0)-native[self.palm].mean(0)
            def frame(a,b):
                b=unit(b-a*(a@b));return np.stack([a,b,np.cross(a,b)],axis=1)
            approach=-up
            if os.getenv('A1_REACH_ALIGNED_GRASP')=='1':
                shoulder=g[0,jids(self.s)[0],:3,3]
                # World down is NOT a universal pinch approach. In particular,
                # forcing fingertips downward on an upright pen drives the
                # elbow upward into the official head camera.
                contact_world=self.O[self.a,:3,:3]@point+self.O[self.a,:3,3]
                approach=self.O[self.a,:3,:3].T@(contact_world-shoulder)
                if np.linalg.norm(approach-axis*(approach@axis))<1e-5:
                    raise ValueError('Degenerate reach direction at pinch section')
            Q0=frame(axis,approach)@frame(between,forward).T
            palm_roll=float(os.getenv('PRECISION_PALM_ROLL_DEG','0'))
            Q0=axisrot(axis,np.deg2rad(palm_roll))@Q0
            centers=[point,point]
            if os.getenv('PRECISION_ASSISTED_PINCH')=='1':
                ordering=np.sign(((native[self.pads[2]].mean(0)-native[self.pads[1]].mean(0))@Q0.T)@long)
                centers=[point,point-long*ordering*.007,point+long*ordering*.009]
                normals=np.stack([normals[0],normals[1],normals[1]])
            valid_surface=True
            for n,center0 in zip(normals,centers):
                ray=center0+np.linspace(.045,0,180)[:,None]*n;dd=self.sd(ray*1000);ids=np.flatnonzero(dd<.0001)
                if os.getenv('A1_SECTION_RECENTER')=='1' and not len(ids):
                    valid_surface=False;break
                idx=int(ids[0]) if len(ids) else int(abs(dd).argmin());targets.append(ray[idx]*1000)
            if not valid_surface:continue
            target=np.array(targets)
            contact_weight=float(os.getenv('PRECISION_CONTACT_WEIGHT','1'))
            v=native@Q0.T;P0=target[:2].mean(0)-np.array([v[i].mean(0) for i in self.pads[:2]]).mean(0)
            def pose(t):
                v,shape,G=self.shape(t[:31]);Q=mats(t[3:6])@Q0;P=P0+t[:3];return v@Q.T+P,Q,P,shape,G
            sample=np.array([self.a,(self.a+self.b)//2,self.b-1])
            if os.getenv('A1_GRASP_INITIAL_REACH_ONLY')=='1':sample[:]=self.a
            Fpose=self.O[sample];u,e,w=jids(self.s);S=np.median(g[self.a:self.b,u,:3,3],axis=0)
            upright=os.getenv('PRECISION_UPRIGHT')=='1'
            if upright:S=g[0,u,:3,3].copy()
            camera_body=os.getenv('PRECISION_CAMERA_BODY')=='1'
            if camera_body:
                camera=np.load(self.p/self.row['recorded_view']/'extrinsics.npz')['T_world_from_camera_cv'][0,:3,3]
                eyes=g[0,[names.index('L_Eye'),names.index('R_Eye')],:3,3].mean(0)
                S=g[0,u,:3,3]+camera-eyes
            def loss(t):
                v,Q,P,shape,G=pose(t);err=[];sd=self.sd(v)
                if os.getenv('A1_NATIVE_PALM_CLEARANCE')=='1':
                    native_vertices=self.sk.points(G)
                    # The web and thenar surface also deform with the thumb.
                    # A hull frozen in the rest pose misses that intersection.
                    palm_hull=ConvexHull(native_vertices[self.palm_ids]).equations
                    plane=native_vertices[self.distal_skin]@palm_hull[:,:3].T+palm_hull[:,3]
                    err.extend(np.minimum(np.sort(plane.max(1))[:40]-.8,0)*15)
                if os.getenv('A1_SEGMENT_CLEARANCE')=='1':
                    from native_hand_self import opposing_segment_residual
                    err.extend(opposing_segment_residual(self.sk.points(G),self.sk,self.ids)*25)
                for ids,p,n in zip(self.pads[:len(target)],target,normals):
                    d=v[ids]-p;idx=np.argsort((d*d).sum(1))[:7];q=d[idx];err.extend((q@n-.3)*2*contact_weight);err.extend((q.mean(0)-n*(q.mean(0)@n))*.9*contact_weight)
                if os.getenv('A1_SURFACE_NORMAL_FIT')=='1':
                    # Positional pad targets can sit on a cap/rounded shoulder
                    # while looking close to a shaft section. Optimize actual
                    # surface normals as well as point-to-surface contact.
                    measured=[]
                    for ids,n in zip(self.pads[:len(target)],normals):
                        near=ids[np.argsort(abs(sd[ids]))[:7]];points=v[near]
                        gradient=np.stack([(self.sd(points+.4*a)-self.sd(points-.4*a))/.8 for a in np.eye(3)],1)
                        normal=unit(unit(gradient).mean(0));measured.append(normal)
                        err.append(max(0,.93-normal@n)*60)
                        err.append(max(0,abs(normal@long)-.18)*40)
                    err.append(max(0,measured[0]@measured[1]+.85)*60)
                flex=t[15:27].reshape(4,3)
                # All four long fingers follow one flexion synergy with small geometry-dependent deviations.
                err.extend((np.diff(flex,axis=0)*.32).ravel());err.extend(np.maximum(0,abs(np.diff(flex,axis=0))-12).ravel()*1.4)
                for i in range(5):
                    for j in range(i+1,5):
                        distance=cdist(v[self.sk.digit[i][::4]],v[self.sk.digit[j][::4]])
                        err.extend(np.minimum(np.sort(distance.ravel())[:4]-2.5,0)*4)
                err.extend(np.minimum(np.sort(sd)[:25]+1.2,0)*3.5)
                err.extend(np.minimum(np.sort(v@up-floor*1000)[:30]-.6,0)*4.5)
                err.extend((t[6:15]-seed[6:15])*.5);err.extend(t[27:31]*.24);err.extend(t[:3]*.025)
                if hasattr(self,'thumb_model'):
                    err.extend((t[9:15]-self.thumb_model.project(t)[9:15])*30)
                bend,roll,flex,dev=np.deg2rad(t[31:43].reshape(3,4).T)
                el=rest[e,:3,:3]@axisrot([1,0,0],bend)@axisrot(unit(rest[w,:3,3]),roll);wr=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
                U=Fpose[:,:3,:3]@Q@tr(wr)@tr(el);E=mv(Fpose[:,:3,:3],P*.001)+Fpose[:,:3,3]-mv(U@el,rest[w,:3,3]);Sh=E-mv(U,rest[e,:3,3])
                err.extend(((Sh-S-t[43:46]) * [800,800,800]).ravel())
                err.extend(t[43:46]*50)
                err.extend(np.minimum(((E-Sh)@lateral_world)*(1 if self.s=='R' else -1),0)*190)
                if os.getenv('A1_REACH_ALIGNED_GRASP')=='1':
                    wrist_world=mv(Fpose[:,:3,:3],P*.001)+Fpose[:,:3,3]
                    err.extend(np.maximum(E[:,2]-np.minimum(Sh[:,2],wrist_world[:,2])-.015,0)*1500)
                return np.array(err)
            lo=np.r_[[-70]*3,[-1.3]*3,[-1.3]*9,[1]*12,[-8]*4];hi=np.r_[[70]*3,[1.3]*3,[1.3]*9,np.tile([64,80,59],4),[8]*4]
            forearm=float(os.getenv('A1_CANDIDATE_FOREARM_DEG','48'))
            wrist_flex=float(os.getenv('A1_CANDIDATE_WRIST_FLEX_DEG','29'))
            wrist_dev=float(os.getenv('A1_CANDIDATE_WRIST_DEV_DEG','14'))
            lo=np.r_[lo,np.tile([31,-forearm,-wrist_flex,-wrist_dev],3),[-.22,-.25,-.02 if upright else -.3]];hi=np.r_[hi,np.tile([127,forearm,wrist_flex,wrist_dev],3),[.22,.25,.12 if upright else .3]];start=np.r_[seed,np.tile([82,0,0,0],3),[0,0,0]]
            if camera_body:
                lo[-3:]=[-.05,-.06,-.04];hi[-3:]=[.05,.06,.04]
            r=least_squares(loss,np.clip(start,lo+.001,hi-.001),bounds=(lo,hi),max_nfev=100,x_scale='jac',diff_step=.0007)
            if hasattr(self,'thumb_model'):r.x=self.thumb_model.project(r.x)
            v,Q,P,shape,G=pose(r.x);sd=self.sd(v);hit=int(hits_all(G[None],self.sk)[0]);M=np.eye(4);M[:3,:3]=Q;M[:3,3]=P*.001
            areas=[self.area[p][abs(sd[p])<2.5].sum() for p in self.pads]
            measured=contact_patch_metrics(self,v,target)
            recipe={k:v for k,v in os.environ.items() if k.startswith('PRECISION_') or k.startswith('A1_CANDIDATE_') or k in ['A1_NATIVE_PALM_CLEARANCE','A1_GRASP_PRIOR','A1_FINE_CONTACT_FIELD','A1_NATIVE_THUMB_HINGES','A1_SECTION_RECENTER','A1_SEGMENT_CLEARANCE','A1_REACH_ALIGNED_GRASP','A1_GRASP_INITIAL_REACH_ONLY','A1_OPPOSED_PAD_SWAP','A1_SURFACE_NORMAL_FIT']}
            if hasattr(self,'thumb_model'):recipe['thumb_constraint']=self.thumb_model.recipe()
            recipe['native_prior_sha256']=prior_sha
            recipe['solver_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            recipe['provenance']=provenance
            chosen.append(dict(event_index=self.event_index,event_object=str(self.ev.get('object',self.ev.get('link'))),event_side=self.s,M=M,shape=shape,parameters=r.x[:31],arm_parameters=r.x[31:43],stance_reference=S+r.x[43:46],area=areas,depth=-sd.min(),cross=hit,palm_cross=int(palm_hits(G[None],self.sk)[0]),targets=target,normals=normals,cost=r.cost,object_axis=long,section=point,
                               **measured,recipe_json=json.dumps(recipe)))
        return chosen
def run(k):
    row=read(dest/k/'task.json');out=dest/'affordance-review'/k;out.mkdir(exist_ok=True,parents=True)
    for j,e in enumerate(row['events']):
        c=Precision(k,j)
        for i,result in enumerate(c.solve()):
            label='camera' if os.getenv('PRECISION_CAMERA_BODY')=='1' else 'upright' if os.getenv('PRECISION_UPRIGHT')=='1' else 'stance'
            if os.getenv('PRECISION_ASSISTED_PINCH')=='1':label+='-tripod'
            if os.getenv('PRECISION_STABLE_SECTION')=='1':label+='-balanced'
            if os.getenv('PRECISION_PALM_ROLL_DEG'):label+='-roll'+os.environ['PRECISION_PALM_ROLL_DEG']
            if os.getenv('PRECISION_CONTACT_WEIGHT'):label+='-contact'+os.environ['PRECISION_CONTACT_WEIGHT']
            if os.getenv('A1_NATIVE_PALM_CLEARANCE')=='1':label+='-selfclear'
            if os.getenv('A1_GRASP_PRIOR'):label+='-prior'
            if os.getenv('A1_FINE_CONTACT_FIELD')=='1':label+='-fine'
            if os.getenv('A1_NATIVE_THUMB_HINGES')=='1':label+='-hinge'
            if os.getenv('A1_SECTION_RECENTER')=='1':label+='-section'
            if os.getenv('A1_SEGMENT_CLEARANCE')=='1':label+='-meshclear'
            if os.getenv('A1_REACH_ALIGNED_GRASP')=='1':label+='-reachaligned'
            if os.getenv('A1_GRASP_INITIAL_REACH_ONLY')=='1':label+='-initialreach'
            if os.getenv('A1_OPPOSED_PAD_SWAP')=='1':label+='-padswap'
            np.savez_compressed(out/f'event-{j}-pinch-{label}{i}.npz',**result)
            print(k,j,i,'area',np.round(result['area']).tolist(),'depth',round(result['depth'],1),'cross',result['cross'],'normal dot',round(result['measured_normal_dot'],3),'target gaps',result['measured_target_error_mm'].round(2).tolist(),flush=True)
if __name__=='__main__':run(sys.argv[1])
