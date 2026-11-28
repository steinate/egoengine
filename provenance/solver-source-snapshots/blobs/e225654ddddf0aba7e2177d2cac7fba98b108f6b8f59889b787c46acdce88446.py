"""Restore opposed native pad contacts using a permitted body translation and bounded finger adjustments."""
from solve import *
from scipy.ndimage import gaussian_filter1d
import shutil
def signsafe(Q,sigma):
    return R.from_quat(smooth(unroll(R.from_matrix(Q).as_quat()),sigma,axis=0,mode='nearest')).as_matrix()
def normalize_events(row):
    for e in row['events']:
        e.setdefault('start',e.get('begin'));e.setdefault('end_exclusive',e.get('end'))
def sources(row):
    p=dest/row['key'];normalize_events(row);result={}
    for j,e in enumerate(row['events']):
        a,b=e['start'],e['end_exclusive'];path=field_path(row,j,e);cloth=p/'surfaces'/f'{j}.cloth.npz'
        if path.exists():
            field=Field(path)
            if len(field.T)==row['frames']: result[j]=field;continue
        if cloth.exists():
            data=np.load(cloth)
            if len(data['patch'])==row['frames']:result[j]=data['patch']
    return result
def sample_sites(sk):
    # Several spatially distributed skin vertices per distal pad for the refinement.
    return [ix[np.unique(np.linspace(0,len(ix)-1,min(22,len(ix)),dtype=int))] for ix in sk.tip]
def point_arrays(gg,sk):
    return sk.coef[np.concatenate(sample_sites(sk))]@gg[:,sk.bones,:3,:].transpose(0,1,3,2).reshape(len(gg),-1,3)
def contacts(row,g,old,fields):
    res=[]
    for s in 'LR':
        sk=skins[s];P=pads(g,s);P0=pads(old,s);off=np.cumsum([0,*[len(v) for v in sk.tip]])
        for j,ev in active_events(row,s):
            a,b=ev['start'],ev['end_exclusive'];ii=np.arange(a,b);ds=ev.get('digits') or [0,1,2]
            en=dict(event=j,side=s,start=a,end=b,object=ev.get('object') or ev.get('link') or 'cloth',replay_pad_drift_p95_mm=round(float(np.percentile(np.linalg.norm((P-P0)[ii][:,ds],axis=-1),95)*1000),2))
            field=fields.get(j)
            if field is not None:
                vals=[];depth=[]
                for ix in np.array_split(ii,max(1,len(ii)//24)):
                    full=whole_skin(g[ix],sk)
                    if isinstance(field,Field):
                        sd=field.query(full,ix)*1000;depth.extend(np.maximum(0,-sd.min(1)))
                        vals.extend(np.stack([abs(sd[:,sk.tip[d]]).min(1) for d in ds],1))
                    else:
                        # The recorded moving cloth patch supplies unsigned material distance.
                        pt=field[ix]
                        vv=[full[:,sk.tip[d][::3]] for d in ds]
                        vals.extend(np.stack([np.linalg.norm(v[:,:,None]-pt[:,None],axis=-1).min((1,2))*1000 for v in vv],1))
                vals=np.array(vals);need=min(2,len(ds));dist=np.sort(vals,axis=1)[:,need-1]
                en.update(contact_fraction=round(float(np.mean(dist<=3)),4),worst_frame=int(a+dist.argmax()),distance_p95_mm=round(float(np.percentile(dist,95)),2))
                if len(depth):en.update(hand_depth_max_mm=round(float(max(depth)),2),depth_worst_frame=int(a+np.argmax(depth)))
                else:en.update(thin_surface=True)
            res.append(en)
    return res
def fingers_fit(row,x,world,fieldmap):
    n=len(x);f=np.arange(n)
    for s in 'LR':
        sk=skins[s];ids=finger_bones(s);sites=sample_sites(sk);cuts=np.cumsum([0,*map(len,sites)]);sgn=1 if s=='R' else -1
        for _ in range(3):
            gg=fk(x,parents,world);old=angles(x,rest,names,s);bend=np.zeros((n,4,3));counts=np.zeros((n,1,1))
            for j,e0 in active_events(row,s):
                field=fieldmap.get(j)
                if not isinstance(field,Field):continue
                a,b=e0['start'],e0['end_exclusive'];ii=np.arange(a,b);points=point_arrays(gg[ii],sk);digits=e0.get('digits') or [0,1,2]
                d=field.query(points,ii)
                grad=np.stack([(field.query(points+axis*.001,ii)-field.query(points-axis*.001,ii))/.002 for axis in np.eye(3)],-1)
                corr=np.zeros((len(ii),4,3))
                for digit in range(1,5):
                    sl=slice(cuts[digit],cuts[digit+1]);vv=points[:,sl];sd=d[:,sl]
                    # Only the nearest contact patch is attracted. All penetrating sites repel.
                    rank=np.argsort(abs(sd),axis=1)[:,:4];mask=(sd<-.0012).astype(float)*2
                    if digit in digits:np.put_along_axis(mask,rank,1.,axis=1)
                    weight=np.sqrt(mask)
                    bones=ids[digit];joint_pose=gg[ii][:,bones];axis=joint_pose[:,:,:3,2]*sgn;orig=joint_pose[:,:,:3,3]
                    deriv=np.cross(axis[:,None],vv[:,:,None]-orig[:,None]);J=np.einsum('ntjc,ntc->ntj',deriv,grad[:,sl])*weight[:,:,None]
                    err=np.clip(sd+.00035,-.020,.020)*weight;JT=tr(J)
                    dq=np.linalg.solve(JT@J+.00002*np.eye(3),-JT@err[:,:,None])[:,:,0]
                    corr[:,digit-1]=np.clip(deg(dq),-6,6)
                span=np.arange(max(0,a-7),min(n,b+7));w=ease((span-a+7)/7)*ease((b+6-span)/7)
                bend[span]+=corr[np.clip(span-a,0,b-a-1)]*w[:,None,None];counts[span]+=w[:,None,None]
            proposed=np.clip(old+smooth(bend/np.maximum(1,counts),2,axis=0,mode='nearest'),0,np.stack((angular['MCP_max'],[85]*4,[65]*4),1))
            delta=proposed-old;trial=x.copy();trial[:,ids[1:],:3,:3]=x[:,ids[1:],:3,:3]@mats(np.eye(3)[2]*np.deg2rad(delta[...,None]*sgn))
            bits=hits_all(fk(trial,parents,world),sk);w=1.-maximum_filter1d((bits!=0).astype(float),size=9)
            w=np.minimum(w,smooth(w,2,mode='nearest'));trial[:,ids[1:],:3,:3]=x[:,ids[1:],:3,:3]@mats(np.eye(3)[2]*np.deg2rad(delta[...,None]*w[:,None,None,None]*sgn))
            if not hits_all(fk(trial,parents,world),sk).any():x[:,ids[1:]]=trial[:,ids[1:]]
def severity(ee):
    if not ee:return 0
    return max((max(0,.96-e.get('contact_fraction',.96))*25+max(0,e.get('hand_depth_max_mm',0)-2.5)*1.5+max(0,e.get('replay_pad_drift_p95_mm',0)-12)*.09) for e in ee)
def run(row):
    p=dest/row['key'];c=read(p/'analysis.json');src=dict(np.load(p/'source.npz'));raw=p/'first-solution.npz'
    if not raw.exists():shutil.copyfile(p/'worker.npz',raw)
    z=dict(np.load(raw));x=z['local'];world=z['world_transform'];old=fk(src['local'],parents,world);n=len(x);ff=np.arange(n);fields=sources(row)
    first=read(dest/'first-keys.json');is_first=row['key'] in first
    def metric(y):
        G=fk(y,parents,world);q=contacts(row,G,old,fields);h={};jitter=0
        for s in 'LR':
            m,bad=limits(y,G,s);peak=m['肘横移']['max'];jitter=max(jitter,peak);h[s]=dict(joints=m,bad=int(bad.sum()),cross=int(np.count_nonzero(hits_all(G,skins[s]))))
        return h,q,jitter
    h,ev,vel=metric(x);best=(1e8 if vel>8 else severity(ev),x,h,ev,'source-constrained')
    if not is_first and (vel>8 or severity(ev)>1):
        gg=fk(x,parents,world)
        for strength in (.70,1.0):
            y=x.copy();shifts=[];weights=[]
            for s in 'LR':
                u,e,w=jids(s);use=np.zeros(n)
                for j,evt in active_events(row,s):
                    a,b=evt['start'],evt['end_exclusive'];use=np.maximum(use,ease((ff-a+20)/17)*ease((b+19-ff)/17))
                S=gg[:,u,:3,3];G0=gg[:,u,:3,:3];Vgoal=old[:,w,:3,:3]
                turn=mats(clipped(matrot(Vgoal@tr(gg[:,w,:3,:3])),np.deg2rad(62))*use[:,None]*strength)
                oriented=turn@G0
                # Smooth the entire arm rotation about the shoulder as one unit; its local joint limits are invariant.
                axis=unit(gg[:,jids('R')[0],:3,3]-gg[:,jids('L')[0],:3,3]);B=tr(G0)@(gg[:,e,:3,3]-S)[:,:,None]
                for width in (1.4,2.2,3.4,5.,7.5,11.,16.,24.,35.,52.,75.,110.):
                    rot=signsafe(oriented,width);el=(rot@B)[:,:,0]+S
                    lateral=((el-gg[:,names.index('Spine02'),:3,3])*axis).sum(1)*1000
                    if abs(np.diff(lateral)).max()<7.85:break
                y[:,u,:3,:3]=tr(gg[:,parents[u],:3,:3])@rot
                g2=fk(y,parents,world);ps=pads(g2,s);prior=pads(old,s);offset=np.zeros((n,3));total=np.zeros(n)
                for j,evt in active_events(row,s):
                    a,b=evt['start'],evt['end_exclusive'];ii=np.arange(a,b);digits=evt.get('digits') or [0,1,2]
                    delta=(prior[ii][:,digits]-ps[ii][:,digits]).mean(1)
                    # Restore the source material contacts first, then move along actual surface normals.
                    field=fields.get(j)
                    if isinstance(field,Field):
                        tip=skins[s].coef[np.concatenate(skins[s].tip)]
                        sample=lambda q:tip@q[:,skins[s].bones,:3,:].transpose(0,1,3,2).reshape(len(q),-1,3)
                        delta+=patch_shift(field,ii,skins[s],sample(old[ii]),sample(g2[ii])+delta[:,None],digits)
                    elif field is not None:
                        patch=field[ii];anchor=patch.mean(1);delta=.5*delta+.5*(anchor-ps[ii][:,digits].mean(1))
                    span=np.arange(max(0,a-23),min(n,b+23));weight=ease((span-a+23)/19)*ease((b+22-span)/19)
                    offset[span]+=delta[np.clip(span-a,0,len(ii)-1)]*weight[:,None];total[span]+=weight
                shifts.append(offset);weights.append(total)
            correction=(shifts[0]+shifts[1])/np.maximum(1,(weights[0]+weights[1]))[:,None]
            correction=smooth(clipped(correction,.145),3,axis=0,mode='nearest')
            root=int(np.flatnonzero(parents<0)[0]);y[:,root,:3,3]+=correction@world[:3,:3]
            fingers_fit(row,y,world,fields)
            h2,ev2,v2=metric(y);score=severity(ev2)+max(0,v2-8)*1000
            if all(not (d['bad'] or d['cross']) for d in h2.values()) and score<best[0]:best=(score,y,h2,ev2,'contact-stance-'+str(strength))
            if score<.2:break
    score,y,h,ev,kind=best
    if kind!='source-constrained':np.savez_compressed(p/'worker.npz',**dict(z,local=y))
    else:shutil.copyfile(raw,p/'worker.npz')
    c.update(after=h,contacts=ev,refinement=kind,worker_sha256=hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest());(p/'analysis.json').write_text(json.dumps(c,ensure_ascii=False));return row['key']
def safe(r):
    try:return run(r)
    except Exception:(dest/r['key']/'refine.error').write_text(traceback.format_exc());return 'FAILED '+r['key']
if __name__=='__main__':
    rows=read(dest/'index.json')
    if sys.argv[1:]:rows=[r for r in rows if r['key'] in sys.argv[1:]]
    with ProcessPoolExecutor(int(os.environ.get('A1_CPUS','5'))) as pool:
        for k in pool.map(safe,rows):print(k,flush=True)
