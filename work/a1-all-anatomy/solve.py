"""Constrained native-Worker retargeting with source contact patches and a continuous elbow swivel."""
import ctypes as ct,hashlib,json,sys,os,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import maximum_filter1d,map_coordinates
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'a1-knob-anatomy'))
from fit import *
from audit import DIGITS
from prepare import A as dest,remote
from contact import patch_shift
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d as smooth
import warnings
warnings.filterwarnings('ignore',category=UserWarning,message='Gimbal lock.*')
skins={s:Skin(A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),rig,s) for s in 'LR'}
angular={'wrist_flex':[-30,30],'wrist_dev':[-15,15],'elbow':[30,130],'forearm':[-50,50],'MCP_max':[68,80,84,91],'PIP':[0,85],'DIP':[0,65]}
read=lambda p:json.loads(p.read_bytes())
def jids(s):return [names.index(s+'_'+b) for b in ('Upperarm','Forearm','Hand')]
def active_events(row,s):return [(i,e) for i,e in enumerate(row['events']) if str(e.get('side','?'))[0].upper()==s]
def finger_bones(s):return np.array([[names.index(s+'_'+d+str(j)) for j in (1,2,3)] for d in DIGITS])
def matrot(X):return R.from_matrix(X.reshape(-1,3,3)).as_rotvec().reshape(X.shape[:-2]+(3,))
def mats(v):return R.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(v.shape[:-1]+(3,3))
def clipped(v,maxlen):return v*np.minimum(1,maxlen/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-10))
def qslerp(X,Y,amount):return X@mats(matrot(tr(X)@Y)*amount)
def whole_skin(g,sk):
    return sk.coef@g[:,sk.bones,:3,:].transpose(0,1,3,2).reshape(len(g),-1,3)
def hits_all(g,sk):
    fun=ct.CDLL(str(dest/'digits.so')).collisions;P=ct.c_void_p;fun.argtypes=[P,ct.c_int,ct.c_int,P,P,P];fun.restype=None
    F=np.ascontiguousarray(np.concatenate(sk.faces),np.int32);ofs=np.array([0,*np.cumsum([len(v) for v in sk.faces])],np.int32)
    bits=np.zeros(len(g),np.int32)
    for a in range(0,len(g),80):
        block=np.ascontiguousarray(whole_skin(g[a:a+80],sk)*1000,dtype=np.float64)
        fun(block.ctypes.data,len(block),block.shape[1],F.ctypes.data,ofs.ctypes.data,bits[a:].ctypes.data)
    return bits
def neutral_forearm(g,ids,s):
    u,e,w=ids;S=g[:,u,:3,3];H=g[:,w,:3,3]
    _,E,_,_,_,tw,_,_=arm(S,H,g[:,w,:3,:3],g[:,e,:3,3]-S,s,ids)
    neutral=E@axisrot(unit(rest[w,:3,3]),-np.deg2rad(tw));q=R.from_matrix(tr(neutral)@g[:,e,:3,:3]).as_quat()
    return (deg(2*np.arctan2(q[:,:3]@unit(rest[w,:3,3]),q[:,3]))+180)%360-180
def limits(x,g,s,policy=None):
    policy=angular if policy is None else dict(angular,**policy)
    ids=jids(s);u,e,w=ids;hand=relative_angles(tr(rest[w,:3,:3])@x[:,w,:3,:3])
    b=angles(x,rest,names,s);eff=deg(np.arccos(np.clip((unit(g[:,e,:3,3]-g[:,u,:3,3])*unit(g[:,w,:3,3]-g[:,e,:3,3])).sum(1),-1,1)))
    roll=neutral_forearm(g,ids,s);axis=unit(g[:,jids('R')[0],:3,3]-g[:,jids('L')[0],:3,3])
    ep=((g[:,e,:3,3]-g[:,names.index('Spine02'),:3,3])*axis).sum(1)*1000
    result={}
    for key,v,bounds in [('腕屈伸',hand[:,0],policy['wrist_flex']),('腕侧偏',hand[:,1],policy['wrist_dev']),('肘屈曲',eff,policy['elbow']),('前臂旋转',roll,policy['forearm'])]:
        lo,hi=bounds
        result[key]=(v,lo,hi)
    for i,d in enumerate('食中无小'):
        for j,joint in enumerate(['掌指','近指间','远指间']):
            result[d+'指'+joint]=(b[:,i,j],0,[angular['MCP_max'][i],85,65][j])
    out={};bad=np.zeros(len(g),bool)
    for k,(v,lo,hi) in result.items():
        violation=np.maximum(lo-v,v-hi);mask=violation>.08;bad|=mask
        out[k]=dict(min=round(float(v.min()),2),max=round(float(v.max()),2),frames=int(mask.sum()),worst=int(np.argmax(violation)))
    delta=np.r_[0,abs(np.diff(ep))];out['肘横移']=dict(max=round(float(delta.max()),2),p99=round(float(np.percentile(delta,99)),2),worst=int(delta.argmax()),frames=int((delta>8).sum()))
    return out,bad
def fingers(x,z,s,source_g):
    sk=skins[s];ids=finger_bones(s);long=ids[1:];sign=1 if s=='R' else -1
    b=angles(x,rest,names,s);b=np.clip(smooth(b,1.35,axis=0,mode='nearest'),0,np.stack((angular['MCP_max'],[85]*4,[65]*4),1))
    rel=tr(rest[long,:3,:3])@x[:,long,:3,:3]
    spread=np.clip(deg(np.arctan2(rel[:,:,0,2,1],rel[:,:,0,1,1])),-10,10)
    spread=smooth(spread,1.35,axis=0,mode='nearest')
    shape=rest[long,:3,:3]@mats(np.eye(3)[2]*np.deg2rad(b[...,None]*sign))
    shape[:,:,0]=rest[long[:,0],:3,:3]@mats(np.eye(3)[0]*np.deg2rad(spread[...,None]))@mats(np.eye(3)[2]*np.deg2rad(b[:,:,0,None]*sign))
    x[:,long,:3,:3]=shape
    thumb=ids[0];rr=tr(rest[thumb,:3,:3])@x[:,thumb,:3,:3]
    vec=matrot(rr);x[:,thumb,:3,:3]=rest[thumb,:3,:3]@mats(clipped(smooth(vec,1.2,axis=0,mode='nearest'),np.deg2rad([68,55,65])[None,:,None]))
    original=x[:,ids,:3,:3].copy()
    def check():return hits_all(fk(x,parents,z['world_transform']),sk)
    crossed=check()
    if crossed.any():
        # Validate the fallback shape on this same native skin; blend only near collision frames.
        template=rest[ids,:3,:3].copy()
        template[1:]=rest[long,:3,:3]@mats(np.eye(3)[2]*np.deg2rad(np.tile([25,35,20],(4,1))[...,None]*sign))
        weight=np.zeros(len(x))
        for step in range(8):
            if not crossed.any():break
            mask=maximum_filter1d((crossed>0).astype(float),size=13)
            weight=np.minimum(1,weight+.30*smooth(mask,1.5,mode='nearest'))
            x[:,ids,:3,:3]=qslerp(original,template,weight[:,None,None,None])
            crossed=check()
        if crossed.any():
            x[:,ids,:3,:3]=template
            if check().any():
                x[:,ids,:3,:3]=rest[ids,:3,:3]
                if check().any():raise ValueError('bind pose has digit intersections')
    return x
def best_arm(S,H,V,s,ids,ref):
    line=unit(H-S);side=1 if s=='R' else -1;n=len(S);frames=np.arange(n)
    pole=np.broadcast_to([side*.74,-.18,-.86],S.shape)
    swivel=np.arange(-148.,149.,5.);choices=[];els=[]
    for angle in swivel:
        U,E,wr,el,ww,tw,ef,_=arm(S,H,V,mv(axisrot(line,np.deg2rad(angle)),pole),s,ids)
        dw=np.maximum(0,abs(ww)-[29.8,14.8,5])
        score=.15*(dw**2).sum(1)+.12*np.maximum(0,abs(tw)-49.8)**2+32*np.minimum(.3,np.linalg.norm(el-ref,axis=1))**2
        score+=40000*np.maximum(0,-side*(el[:,0]-S[:,0])-.05)**2+.0005*angle**2
        choices.append(score);els.append(el)
    cost=np.stack(choices,1);grid=(swivel[:,None]-swivel[None,:])**2*.25;prev=cost[0];back=[]
    for c in cost[1:]:
        y=prev[:,None]+grid;back.append(y.argmin(0));prev=y.min(0)+c
    idx=[int(prev.argmin())]
    for q in reversed(back):idx.append(int(q[idx[-1]]))
    ang=smooth(swivel[np.array(idx[::-1])],2.0,mode='nearest')
    U,E,wr,el,ww,tw,ef,_=arm(S,H,V,mv(axisrot(line,np.deg2rad(ang)),pole),s,ids)
    axis=unit(rest[ids[2],:3,3]);tt=np.clip(tw,-49.8,49.8);E=E@axisrot(axis,np.deg2rad(tt-tw))
    rel=tr(rest[ids[2],:3,:3])@tr(E)@V
    angles0=relative_angles(rel);F,D,T=np.deg2rad(np.clip(angles0,[-29.8,-14.8,-6],[29.8,14.8,6])).T
    aim=np.stack([-np.sin(F)*np.cos(D),np.cos(F)*np.cos(D),np.sin(D)],1)
    ax=np.cross([0.,1.,0.],aim);swing=axisrot(unit(ax),np.arctan2(np.linalg.norm(ax,axis=1),aim[:,1]))
    return U,E,rest[ids[2],:3,:3]@swing@axisrot([0.,1.,0.],T)
def clamp_reach(S,H,ids):
    _,e,w=ids;l,r=np.linalg.norm(rest[e,:3,3]),np.linalg.norm(rest[w,:3,3])
    rad=lambda deg0:np.sqrt(l*l+r*r+2*l*r*np.cos(np.deg2rad(deg0)))
    return S+unit(H-S)*np.clip(np.linalg.norm(H-S,axis=1),rad(129.7),rad(30.3))[:,None]
def pads(g,s):
    sk=skins[s];return np.stack([sk.coef[ii].mean(0) for ii in sk.tip])@g[:,sk.bones,:3,:].transpose(0,1,3,2).reshape(len(g),-1,3)
def field_path(row,j,e):
    k=row['key'];obj=e.get('object') or e.get('link') or 'null'
    p=dest/'fields/a1-hoi-quality'/k/'objects'/obj/'field.npz'
    return p if p.exists() else dest/k/'surfaces'/f'{j}.npz'
class Field:
    def __init__(self,path):
        data=np.load(path);self.d=data['dist'].T.astype(float);self.lo=data['lo'];self.hi=data['hi'];self.T=data['T']
        self.scale=(np.array(self.d.shape)-1)/(self.hi-self.lo)
    def query(self,points,index):
        T=self.T[index];x=(points-T[:,None,:3,3])@T[:,:3,:3]
        c=((x-self.lo)*self.scale);v=c.clip(0,np.array(self.d.shape)-1)
        return map_coordinates(self.d,v.reshape(-1,3).T,order=1,mode='nearest').reshape(x.shape[:-1])+np.linalg.norm((c-v)/self.scale,axis=-1)
def working_stance(g,row):
    # Score shoulder locations against both arms simultaneously, keeping original contact orientation.
    offsets=np.array([[x,y,z] for x in (-.09,0,.09) for y in (-.12,-.06,0,.06,.12) for z in (-.12,-.06,0,.06,.12)])
    costs=(offsets**2).sum(1)*40
    for s in 'LR':
        ids=jids(s);u,e,w=ids;events=active_events(row,s);ii=np.unique(np.concatenate([np.linspace(ev['start'],ev['end_exclusive']-1,6,dtype=int) for _,ev in events])) if events else []
        if not len(ii):continue
        ii=ii[np.linspace(0,len(ii)-1,min(20,len(ii)),dtype=int)]
        S=g[ii,u,:3,3][None]+offsets[:,None];H=np.broadcast_to(g[ii,w,:3,3],S.shape)
        S=S.reshape(-1,3);H=H.reshape(-1,3);V=np.tile(g[ii,w,:3,:3],(len(offsets),1,1));line=unit(H-S)
        base=np.broadcast_to([(.74 if s=='R' else -.74),-.18,-.86],S.shape);best=np.full(len(H),1e9)
        reach=np.linalg.norm(clamp_reach(S,H,ids)-H,axis=1)
        for deg0 in range(-125,126,20):
            _,_,_,el,ww,tw,_,_=arm(S,H,V,mv(axisrot(line,np.deg2rad(deg0)),base),s,ids)
            ang=(np.maximum(0,abs(ww)-[29,14,6])**2).sum(1)+.4*np.maximum(0,abs(tw)-48)**2
            best=np.minimum(best,.0025*ang+80*reach+450*reach**2+.000045*deg0**2)
        best=best.reshape(len(offsets),-1);costs+=best.mean(1)+.14*best.max(1)
    return offsets[np.argmin(costs)]
def retarget(row):
    for ev in row['events']:
        ev.setdefault('start',ev.get('begin'));ev.setdefault('end_exclusive',ev.get('end'))
    p=dest/row['key'];z=dict(np.load(p/'source.npz'));x=z['local'].copy();original=x.copy();g=fk(x,parents,z['world_transform']);n=len(x);f=np.arange(n);before={};after={};valid=True;states={}
    for s in 'LR':
        m,bad=limits(x,g,s);cross=hits_all(g,skins[s]);before[s]=dict(joints=m,bad=int(bad.sum()),cross=int((cross!=0).sum()));valid&=not bad.any() and not cross.any() and m['肘横移']['max']<=8
    if not valid:
        for s in 'LR':fingers(x,z,s,g)
        # One stance shared by both arms over the entire episode.
        protected=[s for s in 'LR' if active_events(row,s) and before[s]['bad']==0 and before[s]['cross']==0 and before[s]['joints']['肘横移']['max']<=8]
        shift=np.zeros(3) if protected else working_stance(g,row)
        root=int(np.flatnonzero(parents<0)[0]);x[:,root,:3,3]+=tr(z['world_transform'][:3,:3])@shift
        for s in 'LR':
            if s in protected:
                fingerids=finger_bones(s).ravel();x[:,fingerids]=original[:,fingerids];continue
            ids=jids(s);u,e,w=ids;sg=fk(x,parents,z['world_transform']);S=sg[:,u,:3,3];C=sg[:,parents[u],:3,:3]
            # Anatomical lateral arm plane in the original rig's world convention.
            oldH=g[:,w,:3,3];oldV=g[:,w,:3,:3];V=R.from_quat(smooth(unroll(R.from_matrix(oldV).as_quat()),1.65,axis=0,mode='nearest')).as_matrix()
            H=smooth(oldH,1.15,axis=0,mode='nearest');newpads=pads(sg,s);oldpads=pads(g,s)
            weights=np.full((n,5),.12);loaded=np.zeros(n)
            for j,ev in active_events(row,s):
                a,b=ev['start'],ev['end_exclusive'];ii=np.arange(a,b);load=ease((f-a+7)/7)*ease((b+6-f)/7);loaded=np.maximum(loaded,load)
                fingers0=ev.get('digits') or [0,1,2]
                weights[:,fingers0]+=load[:,None]
            weights/=weights.sum(1)[:,None]
            target=(oldpads*weights[:,:,None]).sum(1);local=((newpads-sg[:,None,w,:3,3])@sg[:,w,:3,:3]);anchor=(local*weights[:,:,None]).sum(1)
            baseh=H.copy()
            for step in range(3):
                h=clamp_reach(S,H,ids);U,E,wr=best_arm(S,h,V,s,ids,g[:,e,:3,3])
                ref=h+mv(E@wr,anchor)
                err=target-ref
                if step<2:H=H+.85*loaded[:,None]*clipped(smooth(err,1.2,axis=0,mode='nearest'),.042)
            x[:,u,:3,:3]=tr(C)@U;x[:,e,:3,:3]=tr(U)@E;x[:,w,:3,:3]=wr
            # ContactOpt-style surface matching, followed by whole-arm constrained projection.
            now=fk(x,parents,z['world_transform']);corr=np.zeros((n,3));weight=np.zeros(n)
            tips=skins[s].coef[np.concatenate(skins[s].tip)]
            matskin=lambda v:tips@v[:,skins[s].bones,:3,:].transpose(0,1,3,2).reshape(len(v),-1,3)
            for ej,ev in active_events(row,s):
                path=field_path(row,ej,ev)
                if not path.exists():continue
                field=Field(path)
                if len(field.T)!=n:continue
                a,b=ev['start'],ev['end_exclusive']
                if b<=a:continue
                ii=np.arange(a,b);delta=patch_shift(field,ii,skins[s],matskin(g[ii]),matskin(now[ii]),ev.get('digits') or [0,1,2])
                span=np.arange(max(0,a-8),min(n,b+8));weight0=ease((span-a+8)/8)*ease((b+7-span)/8)
                corr[span]+=delta[np.clip(span-a,0,len(delta)-1)]*weight0[:,None];weight[span]+=weight0
            if weight.any():
                H=h+smooth(corr/np.maximum(1,weight[:,None]),1.5,axis=0,mode='nearest')
                h=clamp_reach(S,H,ids);U,E,wr=best_arm(S,h,now[:,w,:3,:3],s,ids,now[:,e,:3,3])
                x[:,u,:3,:3]=tr(C)@U;x[:,e,:3,:3]=tr(U)@E;x[:,w,:3,:3]=wr

    else:shift=np.zeros(3)
    gg=fk(x,parents,z['world_transform']);contact=[]
    for s in 'LR':
        m,bad=limits(x,gg,s);cross=hits_all(gg,skins[s]);after[s]=dict(joints=m,bad=int(bad.sum()),cross=int((cross!=0).sum()),cross_frames=np.flatnonzero(cross).tolist());sk=skins[s];refpads=pads(g,s);curpads=pads(gg,s)
        for j,ev in active_events(row,s):
            a,b=ev['start'],ev['end_exclusive'];i=np.arange(a,b);ds=ev.get('digits') or [0,1,2];entry=dict(event=j,side=s,start=a,end=b,object=ev.get('object') or ev.get('link'),replay_pad_drift_p95_mm=round(float(1000*np.percentile(np.linalg.norm((curpads-refpads)[a:b,ds],axis=-1),95)),2))
            path=field_path(row,j,ev)
            if path.exists():
                field=Field(path)
                if len(field.T)==n:
                    joints=sk.bones;skin=sk.coef[np.concatenate(sk.tip)];cuts=np.cumsum([len(ii) for ii in sk.tip])[:-1];values=[];depths=[]
                    for idx in np.array_split(i,max(1,len(i)//64)):
                        if len(idx)==0:continue
                        vv=skin@gg[idx][:,joints,:3,:].transpose(0,1,3,2).reshape(len(idx),-1,3);d=field.query(vv,idx)*1000
                        values.append(np.stack([np.min(np.abs(seg),axis=1) for seg in np.split(d,cuts,axis=1)],1))
                        depths.extend(np.maximum(0,-d.min(1)))
                    feat=np.concatenate(values);required=min(2,len(ds)); hit=(feat[:,ds]<3).sum(1)>=required
                    entry.update(contact_fraction=round(float(hit.mean()),4),pad_depth_max_mm=round(float(max(depths)),2),worst_frame=int(a+np.argmax(np.sort(feat[:,ds],axis=1)[:,required-1])))
            contact.append(entry)
    result=dict(z,local=x)
    if valid:(p/'worker.npz').write_bytes((p/'source.npz').read_bytes())
    else:np.savez_compressed(p/'worker.npz',**result)
    digest=hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest()
    report=dict(key=row['key'],source=row['source'],worker_sha256=digest,stance_shift_m=shift.tolist(),limits=angular,before=before,after=after,contacts=contact)
    (p/'analysis.json').write_text(json.dumps(report,ensure_ascii=False));return row['key']
def unroll(q):
    q=q.copy();q[1:]*=np.cumprod(np.where((q[:-1]*q[1:]).sum(1)<0,-1,1))[:,None];return q
def one(r):
    try:return retarget(r)
    except Exception:(dest/r['key']/'solve.error').write_text(traceback.format_exc());return 'FAILED '+r['key']
if __name__=='__main__':
    rows=read(dest/'index.json');args=sys.argv[1:];rows=[r for r in rows if not args or r['key'] in args]
    with ProcessPoolExecutor(int(os.environ.get('A1_CPUS','5'))) as pool:
        for res in pool.map(one,rows,chunksize=1):print(res,flush=True)
