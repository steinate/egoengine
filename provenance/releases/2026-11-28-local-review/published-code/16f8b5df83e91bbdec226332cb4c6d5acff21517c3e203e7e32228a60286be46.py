"""Assemble the two disjoint cube motions, validate the final file, and publish the two views."""
from cube_render import *
from cube_load import trial,physics
from refine import contacts
import native_audit,view_audit
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def settle_girdle(c,x):
 # Share submillimetre torso lateral impulses between the thorax and both clavicles.
 # Both shoulders and all distal segments retain their world transforms exactly.
 W=c.z['world_transform'];G=fk(x,parents,W);axis=unit(G[:,jids('R')[0],:3,3]-G[:,jids('L')[0],:3,3])
 # Minimize the torso compensation needed to bound elbow travel relative to the chest.
 sp=G[:,names.index('Spine02'),:3,3];ep=np.stack([((G[:,jids(s)[1],:3,3]-sp)*axis).sum(1) for s in 'LR'])
 ed=np.diff(ep);lo=(ed-.0079).max(0);hi=(ed+.0079).min(0);assert np.all(lo<=hi)
 def walk(lo,hi):
    ans=np.zeros(len(lo)+1)
    for i in range(len(lo)):ans[i+1]=ans[i]+np.clip(-ans[i]*.30,lo[i],hi[i])
    return ans
 corr=(walk(lo,hi)+walk(-hi[::-1],-lo[::-1])[::-1])*.5;assert abs(corr).max()<.018
 disp=corr[:,None]*axis;x[:,0,:3,3]+=disp@W[:3,:3]
 for s in 'LR':
    cl=parents[jids(s)[0]];x[:,cl,:3,3]-=mv(tr(G[:,parents[cl],:3,:3]),disp)
 return x
def assemble(k,ls,rs):
 c=Stack(k,'L');o=c.out;pkg=o/'cube-contact';pkg.mkdir(exist_ok=True);x=c.z['local'].copy();used=np.zeros(len(x),bool);selected={}
 for s,choice in zip('LR',[ls,rs]):
    c=Stack(k,s);src=o/choice;y=np.load(src/'worker.npz')['local'];mask=np.arange(len(x));mask=(mask>c.a-88)&(mask<c.b+79)
    base=c.z["local"]; x[mask,:,:3,3]+=y[mask,:,:3,3]-base[mask,:,:3,3]
    for j in [*jids(s),*c.ids.ravel()]:x[mask,j,:3,:3]=y[mask,j,:3,:3]
    used|=mask
    for suffix in ['grip.npz','open.npz']:
        fn=s+'-'+suffix;shutil.copy2(src/fn,o/fn);shutil.copy2(src/fn,pkg/fn)
    for n in ['choice.json','rollout.json','metrics.json']:
        if (src/n).is_file():shutil.copy2(src/n,pkg/(s+'-'+n))
    shutil.copy2(o/(s+'-spider.json'),pkg/(s+'-initial-spider.json'));selected[s]=choice
 if k.endswith('left_right'):x=settle_girdle(c,x)
 np.savez_compressed(o/'worker.npz',**dict(c.z,local=x));shutil.copy2(c.p/'worker.npz',pkg/'parent-worker.npz');(pkg/'selection.json').write_text(json.dumps(selected))
def verify(k):
 c=Stack(k,'L');o=c.out;pkg=o/'cube-contact';sha=digest(o/'worker.npz');z=np.load(o/'worker.npz');x=z['local'];W=z['world_transform'];G=fk(x,parents,W)
 assert np.array_equal(z['source_frame'],c.z['source_frame']) and np.array_equal(W,c.z['world_transform']);cfg=read(c.p/'analysis.json');src=np.load(c.p/'source.npz');events=contacts(c.row,G,fk(src['local'],parents,src['world_transform']),c.fs)
 h={};loads=[];recipes={};bi=np.flatnonzero(paired(G)).tolist()
 for s in 'LR':
    c=Stack(k,s);q,bad=limits(x,G,s);cross=int(np.count_nonzero(hits_all(G,c.sk)))
    h[s]=dict(joints=q,bad=int(bad.sum()),cross=cross,peak_steps={names[j]:round(peakrot(x[:,j,:3,:3]),2) for j in [*jids(s),*c.ids.ravel()]},**motion(G,x)[s])
    assert not bad.any() and not cross and not bi,(h[s],bi)
    sel=o/read(pkg/'selection.json')[s];choice=read(sel/'choice.json')['contacts'] if (sel/'choice.json').exists() else next(r for r in read(sel/'metrics.json')['trials'] if r['passed']);force=choice['preload_N'];pos=trial(c,x,force);neg=trial(c,x,force,True);assert pos['passed'] and not neg['passed'],(s,pos,neg)
    e=dict(event=c.j,start=c.a,end=c.b,object=c.ev['object'],mass_kg=pos['mass_kg'],mass_from_asset=True,friction=pos['friction'],contacts=pos,no_hand=neg);loads.append(e)
    ii=np.arange(c.a,c.b);d=c.field.query(whole_skin(G[ii],c.sk),ii)*1000
    grip=np.load(o/(s+'-grip.npz'));loc=(whole_skin(G[ii],c.sk)-c.O[ii,None,:3,3])@c.O[ii,:3,:3]*1000;groups=[*c.pads,c.palm];areas=[]
    for j,gp in enumerate(groups):
        face=(loc[:,gp]-grip['targets'][j])@grip['normals'][j];areas.append(((abs(d[:,gp])<=2.5)&(abs(face)<3.5))@c.area[gp])
    areas=np.array(areas);opposed=(areas[0]>0)&((areas[1:5]>0).sum(0)>=2);recipes[s]=dict(object=c.ev['object'],frames=[c.a,c.b],approach='over top',contacts='thumb and fingers on opposing side faces; palm near top',contact_fraction=float(opposed.mean()),median_area_mm2=np.median(areas,axis=1).tolist(),hand_depth_p95_mm=float(np.percentile(-d.min(1),95)),rollout=pos)
    T=c.O[max(0,c.a-35)];ztable=(c.obj@T[:3,:3].T+T[:3,3])[:,2].min();gap=float((whole_skin(G[max(0,c.a-35):c.b],c.sk)[:,:,2].min()-ztable)*1000)
    recipes[s]['table_clearance_mm']=gap;recipes[s]['hand_depth_max_mm']=float(-d.min())
    assert gap>=0 and recipes[s]['contact_fraction']>=.95 and h[s]['joints']['肘横移']['max']<=8 and h[s]['wrist_accel_peak_mm_frame2']<=14,(s,recipes[s],h[s])
 (o/'free-load.json').write_text(json.dumps(dict(worker_sha256=sha,engine='MuJoCo '+physics.mj.__version__,events=loads)))
 (pkg/'measurements.json').write_text(json.dumps(recipes));cfg.update(before=cfg['after'],after=h,contacts=events,cube_grip=recipes,worker_sha256=sha);(o/'analysis.json').write_text(json.dumps(cfg,ensure_ascii=False));(o/'bilateral.json').write_text(json.dumps(dict(worker_sha256=sha,frames=bi)))
 for v in ('tasks','front','task.json'):
    if not (o/v).exists():(o/v).symlink_to(c.p/v)
 native_audit.dest=view_audit.dest=o.parent;assert not native_audit.run(c.row)[1];view_audit.inspect(k)
 print(k,[(s,recipes[s]['contact_fraction'],recipes[s]['hand_depth_p95_mm']) for s in 'LR'],flush=True)
def promote(k):
 c=Stack(k,'L');o=c.out;r=o/'rendered';v=r/'videos'/(k+'.mp4');assert digest(v)==read(v.with_suffix('.json'))['sha256']
 for name in ('analysis.json','worker.npz','native.json','bilateral.json','view-audit.json','free-load.json'):shutil.copy2(o/name,c.p/name)
 shutil.copytree(o/'cube-contact',c.p/'cube-contact',dirs_exist_ok=True)
 base=dest/'review'
 for view in ('tasks','front'):shutil.copytree(r/view,base/k/view,dirs_exist_ok=True)
 for media in (r/'videos').glob(k+'.*'):shutil.copy2(media,base/'videos'/media.name)
 from validate_video import check
 from visual_review import inspect
 check(base/'videos'/v.name);inspect(c.row)
if __name__=='__main__':{'assemble':assemble,'verify':verify,'promote':promote}[sys.argv[1]](*sys.argv[2:])
