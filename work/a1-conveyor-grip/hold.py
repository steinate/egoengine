"""Transport a collision-screened native hand pose in the original object's frame."""
from check import *
from contact_gaps import native_mats,native_params,least_squares,Rot
from transport import mix,sha
from scipy.optimize import minimize
import shutil
def ease(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)
def run(key):
    src=C/'fitted'/key;dest=C/'carry'/key;dest.mkdir(parents=True,exist_ok=True)
    h=np.load(R/'a1-renderpeople-sample/prior.npz');data=dict(np.load(src/'worker.npz'));local=data['local'];old=local.copy();cfg=json.loads((src/'config.json').read_text())
    for row in cfg['events']:
        side=row['side'];b,e=row['start'],row['end_exclusive'];bag=row['kind']=='wrap'
        skpath=R/'a1-slender-grip/a1-slender-grip'/('skin-'+side+'.npz');sk=Skin(skpath,h,side);palm,pads,area=pad_geometry(h,sk,skpath,side)
        arm=[sk.names.index(side+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')]
        fingers=[sk.names.index(side+'_'+n+str(i)) for n in ('Thumb','Index','Mid','Ring','Pinky') for i in (1,2,3)]
        objects=C/'a1-hoi-quality'/key/'objects';T,sd=field_data(objects/row['object']/'field.npz')
        g=fk(old,h['parents'],data['world_transform']);rw=np.linalg.inv(T)@g[:,arm[-1]]
        out=np.array(row['outward_local']);n=np.array(row['thumb_face_normal']);tg=np.array(row['anchors_local_mm'])
        proposals=[]
        for f in range(b,e,1 if bag else 4):
            v=sk.points(g[f]);x=(v-T[f,:3,3]*1000)@T[f,:3,:3];d=sd(x)
            if hits(v[sk.faces[1]],v[sk.faces[2]]):continue
            ps=pads[:5 if bag else 3]
            err=[np.linalg.norm(x[p]-goal,axis=1).min() for p,goal in zip(ps,tg)]
            score=max(0,-d.min())*2+np.mean(err)*.38-area[palm][abs(d[palm])<2].sum()*.001
            proposals.append((score,f,x))
        json_table=1000*json.loads((C/'a1-layout'/key/'fit.json').read_text())['table_corners'][0][2]
        best=None
        for _,f,x in sorted(proposals,key=lambda r:r[0])[:7]:
            ps=pads[:5 if bag else 3];center=rw[f,:3,3]*1000
            def transform(q):
                return (x-center)@Rot.from_rotvec(q[3:]*.02).as_matrix().T+center+q[:3]
            def residual(q):
                v=transform(q);d=sd(v)
                contact=[np.partition(abs(d[p]-.35),4)[:5] for p in ps]
                pos=[np.linalg.norm(v[p]-target,axis=1).min() for p,target in zip(ps,tg)]
                loss=18*max(0,-d.min()+.1)**2+np.mean(np.maximum(0,-d)**2)*20+sum((t*t).mean() for t in contact)*1.5+np.sum(np.square(pos))*.11
                if bag:
                    # The object's lowest pose limits how far the fingers may curl underneath it.
                    table_z=json_table;sample=T[b:e:9,2,:3];heights=(v@sample.T).min(0)+T[b:e:9,2,3]*1000
                    loss+=35*max(0,table_z+1-heights.min())**2
                    loss+=np.mean(np.partition(abs(d[palm]-.35),55)[:56]**2)*4
                else:
                    for i in (0,1):
                        near=np.linalg.norm(v[ps[i]]-tg[i],axis=1)
                        close=ps[i][np.argsort(near)[:10]]
                        loss+=8*np.partition(abs(d[close]-.18),2)[2]**2
                return loss+.006*np.sum(q*q)
            opt=minimize(residual,np.zeros(6),method='Powell',bounds=[(-16,16)]*3+[(-9,9)]*3,options=dict(maxiter=23,ftol=.0005))
            if best is None or opt.fun<best[0]:best=(opt.fun,f,opt.x)
        score,donor,shift=best;rel=rw[donor].copy();rel[:3,3]+=shift[:3]/1000;rel[:3,:3]=Rot.from_rotvec(shift[3:]*.02).as_matrix()@rel[:3,:3]
        rest=h['rest'][arm,:3,:3];torso=h['parents'][arm[0]];lo=np.array([-.15,-.4,-2.7,-2.7,-2.7,.10,-1.65,-.40,-.85]);hi=np.array([.65,.4,2.7,2.7,2.7,2.45,1.65,.40,.85])
        long_axis=unit(h['rest'][arm[-1],:3,3]);clav_axis=np.array([0.,1.,0.])
        def expanded(q):
            mats=native_mats(q[:9],rest)
            mats[0]=mats[0]@Rot.from_rotvec(q[10]*clav_axis).as_matrix()
            mats[2]=mats[2]@Rot.from_rotvec(q[9]*long_axis).as_matrix()
            return mats
        qs=None;start=row['approach_start']
        for f in range(start,e):
            a=ease((f-start)/max(1,b-start-9));pre=1-ease((f-(b-13))/13)
            wanted=rel.copy();wanted[:3,3]+=pre*(out*.040+np.linalg.inv(T[f])[:3,:3]@np.array([0,0,.024]))
            destpose=np.linalg.inv(g[f,torso])@T[f]@wanted
            sourcepose=np.linalg.inv(g[f,torso])@g[f,arm[-1]]
            destpose[:3,3]=a*destpose[:3,3]+(1-a)*sourcepose[:3,3];destpose[:3,:3]=mix(sourcepose[:3,:3],destpose[:3,:3],a)
            m=old[f,arm].astype(float);q0=native_params(m[:,:3,:3],rest).clip(lo+1e-7,hi-1e-7);offset=m[:,:3,:3]@native_mats(q0,rest).transpose(0,2,1)
            q0=np.r_[q0,0.,0.]
            if qs is None:qs=q0
            def residual(q):
                mats=offset@expanded(q);P=m[0,:3,3].copy();rr=mats[0]
                for i in (1,2,3):P+=rr@m[i,:3,3];rr=rr@mats[i]
                return np.r_[3800*(P-destpose[:3,3]),320*Rot.from_matrix(rr.T@destpose[:3,:3]).as_rotvec(),(q-q0)*np.r_[np.full(9,1.4),4.,7.],(q-qs)*7]
            qs=least_squares(residual,qs,bounds=(np.r_[lo,-1.05,-.30],np.r_[hi,1.05,.30]),max_nfev=45,ftol=1e-6).x
            local[f,arm,:3,:3]=offset@expanded(qs)
            local[f,fingers,:3,:3]=mix(old[f,fingers,:3,:3],old[donor,fingers,:3,:3],ease((f-start)/(b-start-4)))
        row.update(transport_anchor_frame=int(donor),transport_shift_mm=shift[:3].tolist(),transport_rotvec_rad=(shift[3:]*.02).tolist(),transport_wrist_local=rel.tolist())
        print(key,row['object'],donor,score,flush=True)
    np.savez_compressed(dest/'worker.npz',**data);cfg['worker_sha256']=sha(dest/'worker.npz');cfg['transport_solver_sha256']=sha(Path(__file__))
    (dest/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    for view in ('tasks','front'):
        d=dest/view;d.mkdir(exist_ok=True);shutil.copy2(src/view/'extrinsics.npz',d/'extrinsics.npz')
        m=json.loads((src/view/'input.json').read_text());m['worker']=m['worker'].replace('/fitted/','/carry/');m['worker_sha256']=cfg['worker_sha256'];(d/'input.json').write_text(json.dumps(m))
if __name__=='__main__':
    for k in sys.argv[1:]:run(k)
