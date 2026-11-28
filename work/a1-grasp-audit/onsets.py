"""Read-only checks of the bone animation, moving mesh, camera and event timing behind each published clip."""
import sys,os,json,hashlib,traceback
from pathlib import Path
root=Path(__file__).resolve().parent;run=root.parent
rows=json.loads((root/'batch.json').read_text());lane=int(sys.argv[1]);lanes=int(sys.argv[2]);sys.argv[:]=[sys.argv[0],'--allow-root','--/plugins/carb.tasking.plugin/threadCount=3']
from omni.isaac.kit import SimulationApp
app=SimulationApp({'headless':True})
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
sys.path[:0]=[str(run/'a1-joint-replan/code'),str(run/'a1-slender-grip')]
from audit import Skin,fk
from verify import Geometry,Usd,UsdGeom,triangles,o3
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
prior=np.load(run/'human41/output/worker-mocap-prior.npz');names=[n.split('/')[-1] for n in prior['names']]
tables=read(run/'a1-camera-release/tables.json')
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def surface(geo,e):
    if geo.m['key'].startswith('sort_the_rubbish'):
        st=Usd.Stage.Open(geo.m['stage']);p=st.GetPrimAtPath('/World/'+e['object']+'/Aligned')
        if p:
            xf=UsdGeom.Xformable(p);T=np.stack([np.asarray(xf.ComputeLocalToWorldTransform(i)).T for i in range(geo.n)])
            scale=T[0,:3,:3].copy();verts=(triangles(p)@scale.T).reshape(-1,3);T[:,:3,:3]=T[:,:3,:3]@np.linalg.inv(scale)
            tree=o3.t.geometry.RaycastingScene(nthreads=1);tree.add_triangles(verts.astype('f'),np.arange(len(verts),dtype='uint32').reshape(-1,3))
            return tree,np.linalg.inv(T)
    return geo.get(e)
def runs(mask,ids,atleast=1):
    ix=np.flatnonzero(np.diff(np.r_[False,mask,False]));return [[int(ids[a]),int(ids[b-1])] for a,b in zip(ix[::2],ix[1::2]) if b-a>=atleast]
def ranges(v,th,fr,minimum=4):return runs(v>th,fr,minimum)
def tensor(a):return o3.core.Tensor(np.ascontiguousarray(a,dtype='f'))
def objtree(v,faces):
    sc=o3.t.geometry.RaycastingScene(nthreads=1);sc.add_triangles(tensor(v),o3.core.Tensor(np.ascontiguousarray(faces,dtype='uint32')));return sc
def raycross(sc,x,edges):
    a=x[edges[:,0]];d=x[edges[:,1]]-a
    u=sc.cast_rays(tensor(np.column_stack([a,d])),nthreads=1)['t_hit'].numpy()
    hit=(u>0)&(u<1);return int((np.minimum(u[hit],1-u[hit])*np.linalg.norm(d[hit],axis=1)>.0025).sum())
def scan(r):
 k=r['key'];c=r['config'];view=r['recorded_view'];meta=c['views'][view]['input'];n=r['frames'];path=Path(meta['worker'])
 assert sha(path)==c['motion']['sha256']==c['views']['front']['input']['worker_sha256']
 camera=run/'a1-camera-release/published'/k/view/'extrinsics.npz'
 assert sha(camera)==c['views'][view]['camera_sha256']
 z=np.load(path);g=fk(z['local'],prior['parents'],z['world_transform']);cam=np.load(camera);Tcv=cam['T_camera_cv_from_world'];K=cam['K_fx_fy_cx_cy'];eye=cam['T_world_from_camera_cv'][:,:3,3]
 geo=Geometry(run,dict(meta,key=k));st=None
 tr=tables[k].get('corners');eq=ConvexHull(np.array(tr)[:,:2]).equations if tr else None
 hand={};ar={};ee={};skin={};tips={};edge={};table={};lateral=unit(g[:,names.index('R_Upperarm'),:3,3]-g[:,names.index('L_Upperarm'),:3,3])
 for s in 'LR':
    p=run/'a1-slender-grip'/('skin-'+s+'.npz');sk=Skin(p,prior,s);skin[s]=sk;mesh=np.load(p);tri=mesh['tri'];edge[s]=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
    V=np.array([sk.points(a)*.001 for a in g],dtype='f');hand[s]=V
    s0,el,w=[g[:,names.index(s+'_'+j),:3,3] for j in ['Upperarm','Forearm','Hand']]
    ar[s]=(s0,el,w);tips[s]=np.stack([V[:,ids].mean(1) for ids in sk.tip],1)
    d=w-s0;t=np.clip(((el-s0)*d).sum(1)/np.maximum((d*d).sum(1),1e-10),0,1);ee[s]=((el-(s0+t[:,None]*d))*lateral).sum(1)*(1 if s=='L' else -1)*1000
    table[s]=np.zeros(n)
    if tr:
        for lo in range(0,n,25):
            v=V[lo:lo+25];dist=(v[...,:2]@eq[:,:2].T+eq[:,2]).max(-1)
            table[s][lo:lo+len(v)]=np.minimum(-dist,np.median(np.array(tr)[:,2])-v[...,2]).max(1)*1000
 out={'key':k,'hash':sha(path),'events':[],'table':{},'table_source':tables[k].get('source')};signals={}
 for s in 'LR':out['table'][s]=dict(ranges=ranges(table[s],6,np.arange(n)),peak=round(float(table[s].max()),2),frame=int(table[s].argmax()))
 for j,e in enumerate(c['interaction_windows']):
    s=e['side'][0].upper();b=max(0,e.get('begin',e.get('start')));end=min(n,e.get('end_exclusive',e.get('end')));ids=np.arange(max(0,b-30),end);act=ids>=b
    ev=dict(side=s,b=b,end=end,obj=e.get('object',e.get('link','cloth')),idx=j);out['events'].append(ev)
    sk=skin[s];P=tips[s][ids];proj=P@Tcv[ids,:3,:3].transpose(0,2,1)+Tcv[ids,None,:3,3];uv=proj[:,:,:2]/np.maximum(proj[:,:,2:],1e-6)*K[ids,None,:2]+K[ids,None,2:]
    ok=(proj[:,:,2]>.015)&(uv[:,:,0]>=0)&(uv[:,:,0]<640)&(uv[:,:,1]>=0)&(uv[:,:,1]<360)
    # Proximal forearm/upper arm cylinder in front of the contact pad. Sleeve colour checked independently on RGB.
    line=P-eye[ids,None,:];lens=np.linalg.norm(line,axis=-1);axis=unit(line);obstruct=np.zeros_like(ok)
    for arm in 'LR':
        sh,el,w=ar[arm]
        for a,other,radius,cap in [(sh,el,.056,1),(el,w,.040,.72)]:
            for t in np.linspace(.03,cap,10):
                towards=(a[ids]*(1-t)+other[ids]*t-eye[ids])[:,None,:];along=(towards*axis).sum(-1)
                obstruct|=(along>.02)&(along<lens-.045)&(np.linalg.norm(towards-along[:,:,None]*axis,axis=-1)<radius)
    signals[str(j)+'uv']=uv.astype('f');signals[str(j)+'ok']=ok;signals[str(j)+'arm']=obstruct
    ev['out']=runs(act&~ok.any(1),ids,8);ev['elbow']=runs(act&(ee[s][ids]>45),ids,6);ev['medial_peak']=round(float(ee[s][ids][act].max()),1)
    ev['arc']=runs(act&(ok.any(1))&((obstruct&ok).sum(1)>=.8*ok.sum(1)),ids,6)
    try:
        cloth='vertex' in e;inv=None
        if cloth:
            src=read(Path(meta['layout'])/'fit.json')['source'];st=Usd.Stage.Open(src);mesh=UsdGeom.Mesh(st.GetPrimAtPath('/root/model/triangles'));attr=mesh.GetPointsAttr();faces=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);objpos=[]
        else:
            tree,inv=surface(geo,e)
            if tree is not None:
                TT=np.linalg.inv(inv);points=hand[s][b,sk.tip[1]].mean(0);p=points@inv[b,:3,:3].T+inv[b,:3,3]
                witness=tree.compute_closest_points(tensor(p[None]),nthreads=1)['points'].numpy()[0]
                objpos=(TT[ids,:3,:3]@witness[:,None])[...,0]+TT[ids,:3,3]
            else:tri,track=inv;objpos=[]
        gap=[];depth=[];hits=[];two=[];othergap=[]
        for it,f in enumerate(ids):
            x=hand[s][f];v=x
            if cloth:
                cv=np.array(attr.Get(int(z['source_frame'][f])+1),dtype='f');objpos.append(cv[e['vertex']]);tree=objtree(cv,faces)
            elif isinstance(inv,tuple):
                vtx=tri.reshape(-1,3)@track[f,:3,:3].T+track[f,:3,3];tree=objtree(vtx,np.arange(len(vtx)).reshape(-1,3));objpos.append(vtx.mean(0))
            else:v=x@inv[f,:3,:3].T+inv[f,:3,3]
            ds=tree.compute_distance(tensor(v),nthreads=1).numpy()*1000
            gap.append(ds.min());two.append(sorted(ds[ix].min() for ix in sk.tip)[1])
            hh=0;dep=0.
            if ds.min()<11:
                # Segments crossing the displayed mesh away from both endpoints are direct geometric evidence.
                ee0=edge[s];ee0=ee0[np.min(ds[ee0],axis=1)<18];hh=raycross(tree,v,ee0) if len(ee0) else 0
                if hh>=2 and not cloth:
                    signed=tree.compute_signed_distance(tensor(v),nthreads=1,nsamples=3).numpy();dep=max(0,-signed.min()*1000)
            hits.append(hh);depth.append(dep)
        op=np.asarray(objpos);gap=np.array(gap);d=np.array(depth);hits=np.array(hits);two=np.array(two)
        # Three-frame displacement at an object material point with a separate rotation test at hinges.
        delta=op[3:]-op[:-3];sp=np.linalg.norm(delta,axis=1)*1000
        if 'conveyor' in k:sp=np.maximum(delta[:,2]*1000,0)
        moving=np.r_[sp>3,[False]*3]
        if not cloth and isinstance(inv,np.ndarray):
            rot=TT[ids[3:],:3,:3]@TT[ids[:-3],:3,:3].transpose(0,2,1)
            ang=Rotation.from_matrix(rot).magnitude()*180/np.pi
            moving|=np.r_[ang>2.5,[False]*3]
        ev['penetr']=runs((hits>=3)&((d>=4) if not cloth else True),ids,3)
        ev['cross']=runs(hits>=3,ids,3);ev['peak_mm']=round(float(d.max()),2)
        ev['gap']=runs(act&moving&(gap>12),ids,4);ev['two_gap']=runs(act&(two>12),ids,8)
        ev['motion']=runs(moving,ids,3);ev['pre']=[];ev['competing']=[]
        # Only attribute early motion to this event near its recorded onset. Distinguish overlapping hands.
        expected=e.get('motion_onset',e.get('source_onset',b))
        for a,zend in ev['motion']:
            if a>expected+20 or zend<expected-10:continue
            lo=max(a,expected-10)
            for ql,qr in runs((ids>=lo)&(ids<=min(expected+22,zend))&(gap>12),ids,4):
                earlier=any(gap[(ids>=ql-6)&(ids<ql)]<6)
                if earlier:continue
                competing=[v for v in c['interaction_windows'] if v!=e and v.get('object',v.get('link','cloth'))==ev['obj'] and v.get('start',v.get('begin'))<=qr and v.get('end_exclusive',v.get('end'))>ql]
                (ev['competing'] if competing or cloth else ev['pre']).append([ql,qr])
            break
        signals[str(j)+'gap']=gap.astype('f');signals[str(j)+'cross']=hits.astype('i2');signals[str(j)+'depth']=d.astype('f');signals[str(j)+'motion']=moving
    except Exception as ex:ev['error']=repr(ex);traceback.print_exc()
 (root/'result').mkdir(exist_ok=True);np.savez_compressed(root/'result'/(k+'.npz'),**signals);(root/'result'/(k+'.json')).write_text(json.dumps(out))
def run_timing(r):
 k=r['key'];c=r['config'];meta=c['views'][r['recorded_view']]['input'];z=np.load(meta['worker']);g=fk(z['local'],prior['parents'],z['world_transform']);n=len(g);geo=Geometry(run,dict(meta,key=k));events=[]
 skins={s:Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s) for s in 'LR'}
 for e in c['interaction_windows']:
    s=e['side'][0].upper();oth='L' if s=='R' else 'R';b=e.get('start',e.get('begin'));end=e.get('end_exclusive',e.get('end'));center=e.get('motion_onset',e.get('source_onset',b));center=min(end-1,max(b,center))
    ids=np.arange(max(0,b-75),end);world=np.array([skins[s].points(g[f])*.001 for f in ids]);peer=np.array([skins[oth].points(g[f])*.001 for f in ids]);vflag='vertex' in e
    gaps=[];pair=[];alt=[];ref=[]
    if vflag:
        st=Usd.Stage.Open(read(Path(meta['layout'])/'fit.json')['source']);attr=UsdGeom.Mesh(st.GetPrimAtPath('/root/model/triangles')).GetPointsAttr()
        for i,f in enumerate(ids):
            p=np.array(attr.Get(int(z['source_frame'][f])+1)[e['vertex']]);ref.append(p)
            ds=np.linalg.norm(world[i]-p,axis=-1);gaps.append(ds.min()*1000);pair.append(sorted(ds[j].min()*1000 for j in skins[s].tip)[1]);alt.append(1000*np.linalg.norm(peer[i]-p,axis=1).min())
        angles=np.zeros(len(ids)-5)
    else:
        tree,inv=surface(geo,e)
        if tree is None:
            tri,tr=inv;TT=tr;ref=tr[ids,:3,3]
        else:
            TT=np.linalg.inv(inv);w=skins[s].points(g[center]).mean(0)*.001;p=inv[center,:3,:3]@w+inv[center,:3,3]
            q=tree.compute_closest_points(tensor(p[None]),nthreads=1)['points'].numpy()[0]
            ref=(TT[ids,:3,:3]@q[:,None])[...,0]+TT[ids,:3,3]
        angles=Rotation.from_matrix(TT[ids[5:],:3,:3]@TT[ids[:-5],:3,:3].transpose(0,2,1)).magnitude()*180/np.pi
        for i,f in enumerate(ids):
            if isinstance(inv,tuple):
                coords=tri.reshape(-1,3)@tr[f,:3,:3].T+tr[f,:3,3];tree=objtree(coords,np.arange(len(coords)).reshape(-1,3));p=world[i];o=peer[i]
            else:p=world[i]@inv[f,:3,:3].T+inv[f,:3,3];o=peer[i]@inv[f,:3,:3].T+inv[f,:3,3]
            ds=tree.compute_distance(tensor(p),nthreads=1).numpy()*1000
            gaps.append(ds.min());pair.append(sorted(ds[j].min() for j in skins[s].tip)[1]);alt.append(tree.compute_distance(tensor(o),nthreads=1).numpy().min()*1000 if ds.min()>6 else 1e4)
    ref=np.array(ref);delta=ref[5:]-ref[:-5];distance=1000*(delta[:,2] if 'conveyor' in k else np.linalg.norm(delta,axis=1));move=np.r_[np.zeros(5,bool),(distance>1.5)|(angles>.8)]
    ranges1=runs(move,ids,3);near=np.minimum(gaps,alt);pair=np.array(pair)
    # Find a motion segment near the independently declared source grasp. If activity has no
    # observed stationary baseline or predates the window substantially, record uncertainty.
    relevant=[(a,bb) for a,bb in ranges1 if bb>=center-12 and a<min(end,center+55)]
    ev=dict(b=b,center=center,early=[],one=[],onset=None,notes='',window=[int(ids[0]),int(ids[-1])])
    if not relevant:relevant=[(a,bb) for a,bb in ranges1 if b-8<=a<end]
    if relevant:
        a,bb=relevant[0];ev['onset']=a
        rated=a>ids[0]+7 and a>=b-30
        # For a fabric sheet, several hands elsewhere on the sheet can propagate deformation.
        if not rated:ev['notes']='入窗时已运动或动作起点与标注不一致'
        if vflag:ev['notes']='布料采用被抓材料点，其他布区也可能带动该点'
        test=(ids>=a)&(ids<=min(bb,a+25));ev['min_gap_onset']=round(float(near[ids==a][0]),2)
        prior_window=(ids<a)&(ids>=a-6)
        if rated and not vflag and not np.any(near[prior_window]<6):
            ev['early']=runs(test&(near>10),ids,4)
        ev['one']=runs(test&(pair>8),ids,5)
        ev['motion_run']=[a,bb]
        ev['early_metrics']=[]
        for first,last in ev['early']:
            jj=(ids>=first)&(ids<=last);dp=ref[ids==last][0]-ref[ids==max(ids[0],first-5)][0]
            ev['early_metrics'].append({'range':[first,last],'min_both_hands_mm':round(float(near[jj].min()),2),'delta_xyz_mm':np.round(dp*1000,2).tolist()})
    else:ev['notes']='未检出可归属的连续起动'
    events.append(ev)
 (root/'onsets').mkdir(exist_ok=True);(root/'onsets'/(k+'.json')).write_text(json.dumps(events))
for i,r in enumerate(rows):
 if i%lanes==lane:
    try:run_timing(r)
    except Exception:traceback.print_exc();print('FAILED',r['key'],flush=True)
os._exit(0)
