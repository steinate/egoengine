"""Search for a near-contact exterior wrist path with dense native skin and explicit casing checks."""
import sys,os
selected=sys.argv[1:]
from auditgeom import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arms import unit,turn
from polish import read,sha,dynamics,sets
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
import shutil
base=run/'a1-grasp-audit-1126'
def casing(meta):
    st=Usd.Stage.Open(meta['stage']);prim=st.GetPrimAtPath('/World/Mechanism')
    if not prim:return None
    chunks=[]
    for p in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or any(a in str(p.GetPath()).lower() for a in ('contact_link','collis')):continue
        try:v=triangles(p).reshape(-1,3)
        except ValueError:continue
        t=np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
        chunks.append(v@t[:3,:3].T+t[:3,3])
    if not chunks:return None
    v=np.concatenate(chunks);tree=objtree(v,np.arange(len(v)).reshape(-1,3));xf=UsdGeom.Xformable(prim)
    def transform(f,owner=st):return np.asarray(xf.ComputeLocalToWorldTransform(0)).T@np.linalg.inv(np.asarray(xf.ComputeLocalToWorldTransform(f)).T)
    return tree,transform
def fit(row,srcdir):
    k=row['key'];view=row['recorded_view'];m=row['config']['views'][view]['input'];cfg=read(run/'a1-contact-refit/smooth'/k/'config.json')
    source=Path(m['worker']) if srcdir==base.name else run/srcdir/'smooth'/k/'worker.npz'
    if srcdir!=base.name:cfg=read(source.with_name('config.json'))
    data=dict(np.load(source));x=data['local'].copy();original=np.load(m['worker'])['local'];g=fk(x,prior['parents'],data['world_transform'])
    geo=Geometry(run,dict(m,key=k));meta=read(run/srcdir/'result'/(k+'.json'))['events'];hp=run/srcdir/'housing'/(k+'.json');houses=read(hp)['events'] if hp.exists() else [{}]*len(meta);shell=casing(m) if any(e.get('ranges') for e in houses) else None;rec={};dirs={}
    for s in 'LR':
        sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);sh,el,wr=[names.index(s+'_'+v) for v in ('Upperarm','Forearm','Hand')];w=g[:,wr,:3,3].copy();shifts=np.zeros_like(w);native=np.arange(0,len(sk.coef),4)
        had=False
        for j,e in enumerate(row['config']['interaction_windows']):
            ev=meta[j];problem=ev['penetr']+houses[j].get('ranges',[])
            if ev['side']!=s or not problem or 'vertex' in e:continue
            tree,inv=surface(geo,e)
            if tree is None:continue
            pids=np.unique(np.r_[native,np.concatenate([a[::3] for a in sk.tip])]);tips=[np.flatnonzero(np.isin(pids,q)) for q in sk.tip]
            src=run/'a1-slender-grip'/('skin-'+s+'.npz');tri=np.load(src)['tri'];edges=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
            J=np.flatnonzero((np.arange(len(w))>=max(0,ev['b']-30))&(np.arange(len(w))<ev['end']))
            flag=np.zeros(len(w))
            for a,b in problem:flag[max(0,a-8):min(len(w),b+9)]=1
            ix=np.unique(np.r_[J[::5],J[-1]]);out=[];prev=np.zeros(3)
            for f in ix:
                if not flag[f]:out.append(np.zeros(3));prev*=0;continue
                t=inv[f];p=sk.points(g[f])*.001
                wi=w[f]@t[:3,:3].T+t[:3,3];surf=tree.compute_closest_points(tensor(wi[None]),nthreads=1)['points'].numpy()[0]
                outward=unit((wi-surf)@t[:3,:3]);approach=unit(w[max(0,ev['b']-18)]-w[ev['b']])
                directions=np.vstack([outward,approach,np.eye(3),-np.eye(3),unit(outward+np.eye(3)),unit(outward-np.eye(3))])
                candidates=np.vstack([np.zeros(3),prev,(directions[:,None]*np.array([.003,.007,.013,.020,.031,.042])[None,:,None]).reshape(-1,3)])
                q=p[pids][None]+candidates[:,None]
                sd=tree.compute_signed_distance(tensor(q@t[:3,:3].T+t[:3,3]),nthreads=1,nsamples=1).numpy()*1000
                gaps=np.array([abs(sd[:,v]).min(1) for v in tips]).T
                pad=np.sort(gaps,axis=1)[:,1];reach=np.min(abs(sd),axis=1)
                loss=12*np.maximum(0,-sd.min(1)-1.2)**2+1.2*np.maximum(0,pad-3)**2+3*np.maximum(0,reach-1.5)**2
                if shell:
                    mt=shell[1](int(f));shell_depth=shell[0].compute_signed_distance(tensor(q@mt[:3,:3].T+mt[:3,3]),nthreads=1,nsamples=1).numpy()*1000
                    loss+=6*np.maximum(0,-shell_depth.min(1)-1.2)**2
                loss+=.022*np.linalg.norm(candidates*1000,axis=1)**2+.11*np.linalg.norm((candidates-prev)*1000,axis=1)**2
                ids=np.unique(np.r_[np.argsort(loss)[:4],0]);adj=[]
                for ii in ids:
                    pts=(p+candidates[ii])@t[:3,:3].T+t[:3,3]
                    hits=raycross(tree,pts,edges)
                    extra=8*min(hits,100)
                    if shell:
                        mt=shell[1](int(f));extra+=6*min(100,raycross(shell[0],(p+candidates[ii])@mt[:3,:3].T+mt[:3,3],edges))
                    adj.append(loss[ii]+extra)
                prev=candidates[ids[np.argmin(adj)]];out.append(prev.copy())
            out=np.array(out);v=np.stack([np.interp(J,ix,p) for p in out.T],1);shifts[J]+=gaussian_filter1d(v,2.2,axis=0,mode='nearest');had=True
        dirs[s]=shifts
        if not had:continue
        P,E,W=[g[:,j,:3,3] for j in (sh,el,wr)];target=W+shifts;a=unit(W-P);b=unit(target-P);l1=np.linalg.norm(E-P,axis=1);l2=np.linalg.norm(W-E,axis=1);D=np.clip(np.linalg.norm(target-P,axis=1),abs(l1-l2)+1e-5,l1+l2-1e-5)
        t=(l1*l1+D*D-l2*l2)/(2*D);pole=unit(E-P-a*((E-P)*a).sum(1,keepdims=True));pole=(turn(a,b)@pole[...,None])[...,0];ep=P+b*t[:,None]+pole*np.sqrt(np.maximum(0,l1*l1-t*t))[:,None]
        Q=turn(E-P,ep-P);U=Q@g[:,sh,:3,:3];F=turn((Q@(W-E)[...,None])[...,0],P+b*D[:,None]-ep)@Q@g[:,el,:3,:3];mask=np.linalg.norm(shifts,axis=1)>1e-7
        for bone,matrix in [(sh,g[:,prior['parents'][sh],:3,:3].swapaxes(-1,-2)@U),(el,U.swapaxes(-1,-2)@F),(wr,F.swapaxes(-1,-2)@g[:,wr,:3,:3])]:x[mask,bone,:3,:3]=matrix[mask]
    dest=root/'smooth'/k;dest.mkdir(parents=True,exist_ok=True);data['local']=x;np.savez_compressed(dest/'worker.npz',**data);np.savez_compressed(dest/'corrections.npz',**dirs)
    cfg['motion']['sha256']=sha(dest/'worker.npz');cfg['refit']={'baseline_worker':m['worker'],'baseline_sha256':sha(m['worker']),'parent_worker':str(source),'parent_sha256':sha(source),'solver_sha256':sha(__file__),'method':'手腕外表面候选与指垫近接、固定机身和相邻帧连续约束','corrections_sha256':sha(dest/'corrections.npz'),'polish':{'before':dynamics(original),'after':dynamics(x)}}
    for v in (view,'front'):
        d=dest/v;d.mkdir(exist_ok=True);info=cfg['views'][v];info['input']=dict(info['input'],worker=str(dest/'worker.npz'),worker_sha256=cfg['motion']['sha256']);(d/'input.json').write_text(json.dumps(info['input']));shutil.copy2(run/'a1-camera-release/published'/k/v/'extrinsics.npz',d/'extrinsics.npz')
    (dest/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print('SOLVED',k,flush=True)
parents=read(root/'keys.json')
for r in rows:
 if r['key'] in selected:
    try:fit(r,parents[r['key']])
    except Exception:traceback.print_exc();print('FAILED',r['key'],flush=True)
