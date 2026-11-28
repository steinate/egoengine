"""Refine the published Worker pose using native skin, recorded contact events and registered scene meshes."""
import sys,os,traceback,hashlib,json
from pathlib import Path
keys=sys.argv[1:]
from auditgeom import *
from arms import apply_ik,turn
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial.transform import Rotation as Rot,Slerp
from scipy.linalg import solve as lin_solve
base=run/'a1-grasp-audit-1126'
rules=read(root/'rules.json')
audit={r['key']:r for r in read(root/'baseline.json')['tasks']}


def ease(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)


def timing(side,events,geometry,world,local,g,wr,skin):
    result=[]
    for raw,metric in events:
        if not metric.get('early'):continue
        b=raw['start'];onset=metric['early'][0][0];donor=min(b+5,raw['end_exclusive']-1)
        tree,inv=surface(geometry,raw)
        if tree is None:continue
        T=np.linalg.inv(inv)
        # Keep the native hold-frame anchor fixed to the moving object until the original hand arrives.
        old=g[:,wr].copy();relative=inv[donor]@old[donor];start=max(0,onset-26)
        digit=[names.index(side+'_'+d+str(i)) for d in ('Thumb','Index','Mid','Ring','Pinky') for i in (1,2,3)]
        for f in range(start,donor):
            m=T[f]@relative;w=ease((f-start)/max(1,onset-start-4))
            world[f,:3,3]=(1-w)*old[f,:3,3]+w*m[:3,3]
            world[f,:3,:3]=old[f,:3,:3]@Rot.from_rotvec(w*Rot.from_matrix(old[f,:3,:3].T@m[:3,:3]).as_rotvec()).as_matrix()
            a=local[f,digit,:3,:3];h=local[donor,digit,:3,:3]
            local[f,digit,:3,:3]=a@Rot.from_rotvec(w*Rot.from_matrix(a.transpose(0,2,1)@h).as_rotvec()).as_matrix()
        result.append(dict(start=start,engage=onset-4,source_hold=donor,target=raw.get('object',raw.get('link'))))
    return result


def shell_tree(meta):
    st=Usd.Stage.Open(meta['stage']);baseprim=st.GetPrimAtPath('/World/Mechanism')
    if not baseprim:return None
    chunks=[]
    for p in Usd.PrimRange(baseprim,Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or 'contact_link' in str(p.GetPath()).lower():continue
        try:t=triangles(p).reshape(-1,3)
        except ValueError:continue
        m=np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
        chunks.append(t@m[:3,:3].T+m[:3,3])
    if not chunks:return None
    v=np.concatenate(chunks);tree=objtree(v,np.arange(len(v)).reshape(-1,3));xf=UsdGeom.Xformable(baseprim)
    def at(f,stage=st):return np.asarray(xf.ComputeLocalToWorldTransform(0)).T@np.linalg.inv(np.asarray(xf.ComputeLocalToWorldTransform(f)).T)
    return tree,at


def constraints(tree,inv,x):
    p=x@inv[:3,:3].T+inv[:3,3]
    hit=tree.compute_closest_points(tensor(p),nthreads=1)
    q=hit['points'].numpy();v=p-q;dist=np.linalg.norm(v,axis=1)
    sign=tree.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy()
    normal=unit(v)*np.where(sign<0,-1.,1.)[:,None]
    return sign,normal@inv[:3,:3]


def solve_task(row):
    k=row['key']; report=audit[k];issues=report['issues'];c=row['config'];view=row['recorded_view'];m=c['views'][view]['input'];p=Path(m['worker'])
    assert sha(p)==c['motion']['sha256']
    src=dict(np.load(p));local=src['local'].copy();n=len(local);g=fk(local,prior['parents'],src['world_transform'])
    geo=Geometry(run,dict(m,key=k));events=c['interaction_windows'];ons=read(base/'onsets'/(k+'.json'));meas=read(base/'result'/(k+'.json'))['events']
    dest=root/'candidates'/k;dest.mkdir(parents=True,exist_ok=True)
    shell=shell_tree(m) if any(i['tag']=='穿机构外壳' for i in issues) else None
    corners=tables[k].get('corners');eq=ConvexHull(np.array(corners)[:,:2]).equations if corners else None
    directions={};configs={}
    for s in 'LR':
        wr=names.index(s+'_Hand');sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s)
        full_sk=sk
        side_events=[(j,e) for j,e in enumerate(events) if e['side'][0].upper()==s]
        target=g[:,wr].copy()
        patches=timing(s,[(e,ons[j]) for j,e in side_events],geo,target,local,g,wr,sk)
        finger=[names.index(s+'_'+d+'1') for d in ('Thumb','Index','Mid','Ring','Pinky')]
        bends=np.array([[1.,0,0]]+[[0,0,1.] for _ in range(4)])
        # Skin quadrature includes distal pads as well as the palm and dorsal surface.
        ix=np.unique(np.r_[np.arange(0,len(sk.coeff),5),np.concatenate([t[::3] for t in sk.tip])])
        weights=np.column_stack([np.isin(ix,dd) for dd in sk.digit])
        tipm=[np.flatnonzero(np.isin(ix,dd)) for dd in sk.tip]
        g0=fk(local,prior['parents'],src['world_transform'])
        samples=np.unique(np.r_[np.arange(0,n,rules['stride']),n-1]);offset=np.zeros((len(samples),8))
        case={}
        for j,e in side_events:
            b=meas[j]['b'];end=meas[j]['end']
            if 'vertex' in e:
                st=Usd.Stage.Open(read(Path(m['layout'])/'fit.json')['source']);cloth=UsdGeom.Mesh(st.GetPrimAtPath('/root/model/triangles'))
                case[j]=(st,cloth, np.array(cloth.GetFaceVertexIndicesAttr().Get()).reshape(-1,3))
            else:case[j]=surface(geo,e)
        table_spans=read(base/'tablemesh'/(k+'.json')).get(s,[])
        for i,f in enumerate(samples):
            frame=int(f);w=target[f,:3,3]
            change=target[f,:3,:3]@g[f,wr,:3,:3].T
            native=sk.points(g0[f])[ix]*.001
            x=(native-g[f,wr,:3,3])@change.T+w
            jac=np.zeros((len(ix),3,8));jac[:,:,:3]=np.eye(3)
            for di,bone in enumerate(finger):
                axis=change@g0[f,bone,:3,:3]@bends[di];anchor=(g0[f,bone,:3,3]-g[f,wr,:3,3])@change.T+w
                jac[:,:,3+di]=np.cross(axis,x-anchor)*weights[:,di,None]
            # Parameters are metres and radians. Re-evaluate closest surfaces each Gauss–Newton step.
            fields=[]
            for j,e in side_events:
                ev=meas[j];start=min(ev['b'],ons[j]['early'][0][0]-5) if ons[j].get('early') else ev['b']
                if not start-30<=f<ev['end']:continue
                if not ev['penetr'] and not ons[j].get('early') and not ons[j].get('one') and not shell:continue
                if 'vertex' in e:
                    stage,cloth,faces=case[j];verts=np.asarray(cloth.GetPointsAttr().Get(int(src['source_frame'][f])+1))
                    # Thin cloth uses the recorded grasp node; a signed interior is undefined.
                    # Preserve its measured surface side using the pre-contact palm direction.
                    tree=objtree(verts,faces);inv=np.eye(4);fields.append((tree,inv,frame>=start,'cloth',verts[int(e['vertex'])]))
                else:
                    tree,inv=case[j]
                    if tree is None:
                        tri,track=inv;t=track[f];v=tri.reshape(-1,3)@t[:3,:3].T+t[:3,3];tree=objtree(v,np.arange(len(v)).reshape(-1,3));t=np.eye(4)
                    else:t=inv[f]
                    fields.append((tree,t,frame>=start,'object',None))
            if shell and any(meas[j]['b']-30<=f<meas[j]['end'] for j,e in side_events):fields.append((shell[0],shell[1](frame),False,'shell',None))
            flags=any(lo-14<=f<=hi+14 for lo,hi in table_spans)
            if not fields and not flags:continue
            q=np.zeros(8);pad_groups=[]
            for tree,t,hold,kind,point in fields:
                if not hold:pad_groups.append([]);continue
                dist,normal=constraints(tree,t,x);pick=[dd[np.abs(dist[dd]).argmin()] for dd in tipm]
                valid=[p for p in pick if abs(dist[p])<.017]
                pad_groups.append(valid)
            for it in range(rules['surface_steps']):
                xx=x+(jac@q[:,None])[...,0]
                mats=[];errs=[]
                def add(J,b,weight):
                    if len(b):mats.append(J*weight);errs.append(b*weight)
                for (tree,t,hold,kind,point),pads in zip(fields,pad_groups):
                    sd,normal=constraints(tree,t,xx)
                    if kind=='cloth':
                        cp=tree.compute_closest_points(tensor(xx),nthreads=1)
                        no=cp['primitive_normals'].numpy();anchor=x.mean(0)-point
                        normal=no*np.where(no@anchor>=0,1.,-1.)[:,None]
                        sd=((xx-cp['points'].numpy())*normal).sum(1)
                    J=(jac*normal[:,:,None]).sum(1)
                    hit=np.flatnonzero((sd<-.0006)&(sd>-.055))
                    if len(hit):add(J[hit],.0004-sd[hit],3/np.sqrt(len(hit)))
                    if hold and pads:add(J[pads],.0005-sd[pads],1.05/np.sqrt(len(pads)))
                if flags and eq is not None:
                    xy=xx[:,:2]@eq[:,:2].T+eq[:,2];ids=np.flatnonzero(xy.max(1)<-.001)
                    if len(ids):
                        lo=ids[xx[ids,2].argmin()];height=np.median(np.array(corners)[:,2])+.003-xx[lo,2]
                        if height>0:add(jac[lo:lo+1,2],np.array([height]),4.)
                if not mats:break
                A=np.vstack(mats);b=np.concatenate(errs)
                reg=np.diag([.30]*3+[.012]*5)
                dq=lin_solve(A.T@A+reg@reg,A.T@b-reg@reg@q,assume_a='pos')
                q+=np.clip(dq,[-.012]*3+[-.09]*5,[.012]*3+[.09]*5)
                q=np.clip(q,[-.065]*3+[-.32]*5,[.065]*3+[.32]*5)
            offset[i]=q
        signal=np.stack([np.interp(np.arange(n),samples,a) for a in offset.T],1)
        signal=gaussian_filter1d(signal,2,axis=0,mode='nearest')
        target[:,:3,3]+=signal[:,:3]
        for di,bone in enumerate(finger):local[:,bone,:3,:3]=local[:,bone,:3,:3]@Rot.from_rotvec(signal[:,3+di,None]*bends[di]).as_matrix()
        body=read(base/'body'/(k+'.json'));risk=np.zeros(n)
        for part in ('hand','forearm'):
            for lo,hi in body[s+part]['ranges']:risk[lo:hi+1]=1
        elbow=any(meas[j]['elbow'] for j,e in side_events)
        if risk.any() or elbow or patches or np.max(abs(signal[:,:3]))>1e-7:
            ang,achieved=apply_ik(local,g,s,names,prior['parents'],target[:,:3,3],target[:,:3,:3],risk)
        else:ang=np.zeros(n)
        configs[s]=dict(timing=patches,swivel_peak_deg=float(abs(np.rad2deg(ang)).max()),max_wrist_offset_mm=float(np.linalg.norm(target[:,:3,3]-g[:,wr,:3,3],axis=1).max()*1000))
        directions[s+'delta']=signal;directions[s+'swivel']=ang
    def smoothness(poses):
        joints=[names.index(s+'_'+j) for s in 'LR' for j in ('Upperarm','Forearm','Hand')]
        mat=poses[:,joints,:3,:3];omega=Rot.from_matrix((mat[1:]@mat[:-1].swapaxes(-1,-2)).reshape(-1,3,3)).as_rotvec().reshape(n-1,-1,3)
        return {name:[round(float(k),3) for k in np.percentile(np.rad2deg(np.linalg.norm(arr,axis=2)),[95,99,100])] for name,arr in [('speed_deg_frame',omega),('accel_deg_frame2',np.diff(omega,axis=0))]}
    src['local']=local;np.savez_compressed(dest/'worker.npz',**src);np.savez_compressed(dest/'corrections.npz',**directions)
    out=dict(c,refit=dict(method=rules,side=configs,baseline_sha256=sha(p),baseline_worker=str(p),solver_sha256={a:sha(root/a) for a in ('solve.py','arms.py','auditgeom.py','rules.json')},motion_statistics={'before':smoothness(np.load(p)['local']),'after':smoothness(local)},corrections_sha256=sha(dest/'corrections.npz')))
    split=sha(dest/'worker.npz');out['motion']=dict(file='worker.npz',sha256=split,source_sha256=sha(p))
    for v in [view,'front']:
        d=dest/v;d.mkdir(exist_ok=True);info=out['views'][v];info['input']=dict(info['input'],worker=str(dest/'worker.npz'),worker_sha256=split)
        import shutil
        shutil.copy2(run/'a1-camera-release/published'/k/v/'extrinsics.npz',d/'extrinsics.npz')
        assert sha(d/'extrinsics.npz')==info['camera_sha256']
        (d/'input.json').write_text(json.dumps(info['input']))
    (dest/'config.json').write_text(json.dumps(out,ensure_ascii=False))
    print('SOLVED',k,flush=True)

for row in sorted(rows,key=lambda r:keys.index(r['key']) if r['key'] in keys else len(keys)):
    if row['key'] not in keys:continue
    try:solve_task(row)
    except Exception:traceback.print_exc();print('FAILED',row['key'],flush=True)
os._exit(0)
