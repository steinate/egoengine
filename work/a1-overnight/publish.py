"""Install a checked pair of media and its replay bundle without replacing already approved tasks."""
import sys,json,hashlib,shutil,zipfile,tempfile,os,mmap,base64,fcntl
from pathlib import Path
from report import A,B,D,load,plan,ledger,physical,reasons,details,main as report
from notes import note
from registered_integrity import check_receipt
from report import frustum,scene_issue
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'a1-parcel-smooth'))
from publish_basic import pub
P=D/'InternData-A1-A基础操作-机械臂与人手对照.html'
S=D/'InternData-A1-90项操作对照-分享版.html'
accepted=B/'published.json'
def sha(p): return pub.sha(p)
def save(p,x):
    tmp=p.with_suffix('.new');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2));tmp.replace(p)
def one_media_page(path, changes, frozen, triplet):
    with path.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        l,r=pub.tag(m,'data');rows=json.loads(m[l:r])
        patches={}
        for row in rows:
            k=row['key']
            if k in frozen:
                expected={'':plan[k]['triplet']} if triplet else plan[k]['original_gallery_clips']
                for suffix,dig in expected.items():
                    a,b=pub.tag(m,'media-'+k+suffix);assert hashlib.sha256(base64.b64decode(m[a:b])).hexdigest()==dig
            if k not in changes:continue
            edit,files=changes[k];edit(row)
            for identifier,file in files.items():
                span=pub.tag(m,identifier);raw=file.read_bytes();patches[span]=base64.b64encode(raw)
        patches[l,r]=json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').encode()
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as dest:
            tmp=Path(dest.name);i=0
            for (a,b),val in sorted(patches.items()):dest.write(m[i:a]);dest.write(val);i=b
            dest.write(m[i:])
    with tmp.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        for edit,files in changes.values():
            for key,p in files.items():
                span=pub.tag(m,key);assert hashlib.sha256(base64.b64decode(m[slice(*span)],validate=True)).hexdigest()==sha(p)
    tmp.chmod(path.stat().st_mode&0o777);os.replace(tmp,path)
def folder(k,v):
    if v=='registered_drawer':return A/'a1-drawer-register'
    return B/'media'/v/k if v.startswith('overnight') else A/'a1-all-grasps/released'/k
def bundle(k,d,q):
    dst=D/'InternData-A1-逐任务IK';dst.mkdir(exist_ok=True)
    dest=dst/(k+'.zip');src=d/'worker.npz'
    if dest.exists():
        with zipfile.ZipFile(dest) as z:
            if json.loads(z.read('config.json'))['worker_sha256']==q['worker']:return dest
    assert sha(src)==q['worker']
    with tempfile.TemporaryDirectory(dir=B) as tmp:
        cfg=load(d/'config.json');cfg.update(worker_sha256=q['worker'],task=k,episode=plan[k]['episode'],hand_review=q,contact_policy=plan[k]['events'])
        f=Path(tmp)/'config.json';f.write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
        items=[(f,'config.json'),(src,'worker.npz'),(HERE/'replay.py','replay.py')]
        if cfg.get('jacket_fit'):
            items.extend((HERE/n,n) for n in ('render_jacket.py','jacket_clearance.py','sleeve_shell.py','covered_skin.py'))
        for v in (plan[k]['view'],'front'):
            for n in ('input.json','extrinsics.npz','render.json'):items.append((d/v/n,v+'/'+n))
        if k=='push_the_storagefurniture_left_arm_middle':
            items.extend((A/'a1-drawer-register'/n,n) for n in ('replay.usda','registration.json','registration.npz'))
        override=cfg.get('scene_override')
        if override:
            scene=B/'registered_scene'/k
            receipt=load(scene/'scene-check.json');assert check_receipt(receipt)
            assert sha(scene/'replay.usda')==load(d/'front/render.json')['inputs'][2]
            for name in ('replay.usda','registration.json','registration.npz','scene-check.json'):
                items.append((scene/name,name))
        if (d/'video.json').exists():items.append((d/'video.json','video.json'))
        pub.compress(dest,items)
    return dest
def prepare(k,v,d,q):
    vw=plan[k]['view'];vid=load(d/'video.json');assert sha(d/'triplet.mp4')==vid['sha'] and vid['motion']==q['worker']
    assert sha(d/'worker.npz')==q['worker']
    if v==plan[k]['variant']:assert vid['sha']==plan[k]['triplet']
    visual=load(B/'seen-new.json').get(k,{}) if (B/'seen-new.json').exists() else {}
    if v.startswith('overnight') and visual.get('triplet')!=vid['sha']:raise ValueError('new video awaits both views')
    observations=visual['note'] if v.startswith('overnight') else note(k)
    for e in frustum(k):
        observations+=f" 官方画面第 {e['event']+1} 段有 {e['certified_outside']}/{e['frames']} 帧整个目标出画。"
    mode='、'.join(dict.fromkeys(e['grip'] for e in q['events']))
    phrase='几何复验通过。'+observations+' '+physical(k,q['worker'])+'。'
    recs={}
    for view in [vw,'front']:
        r=load(d/view/'render.json');meta=load(d/view/'input.json');cal=sha(d/view/'extrinsics.npz')
        assert r['inputs'][0]==q['worker']==meta['worker_sha256'] and cal==r['inputs'][1] and sha(d/view/'pair.mp4')==r['output_sha256'] and r['frames']==plan[k]['frames']
        assert r['max_camera_matrix_error']<1e-7 and r['max_pts_error_s']<.001
        official=A/'a1-all-grasps/cameras'/k/view/'extrinsics.npz';assert sha(official)==cal
        recs[view]=(r,meta)
    arc=bundle(k,d,q);cfg=load(d/'config.json')
    scene=scene_issue(k,v,recs[vw][0]['inputs'][2])
    if scene:phrase+=' '+scene
    def dual(row):
        c=row['config'].copy()
        views={}
        for name,(r,meta) in recs.items():
            views[name]=dict(input=meta,camera_sha256=r['inputs'][1],stage_sha256=r['inputs'][2],robot_sha256=r['inputs'][3],video_sha256=r['output_sha256'])
        c.update(ik=cfg,views=views,interaction_windows=[i['window'] for i in plan[k]['events']],archive=str(arc.relative_to(D)),motion=dict(file='worker.npz',sha256=q['worker']),overnight=q)
        row.update(config=c,conveyor_note=phrase,grip=mode,official_only=True,recorded_view=vw)
        row['qa'].update(worker=q['worker'],note=phrase)
        # Existing view-specific limitations still apply to the locked cameras.
        row['qa']['reasons']=[s for s in row['qa'].get('reasons',[]) if any(t in s for t in ('入镜','出画','遮','机位','相机','画面'))]
        if scene:row['qa']['reasons'].append(scene)
        row['qa']['site']=not row['qa']['reasons']
    def triple(row):
        row.update(graspReview=phrase,grip=mode)
    pair={'media-'+k:d/vw/'pair.mp4','media-'+k+'-front':d/'front/pair.mp4'}
    return (dual,pair),(triple,{'media-'+k:d/'triplet.mp4'}),dict(variant=v,worker=q['worker'],triplet=vid['sha'],archive=str(arc.relative_to(D)))
def main():
    prev=load(accepted) if accepted.exists() else {};first={};second={};seen=load(B/'seen-new.json') if (B/'seen-new.json').exists() else {}
    for k,p in plan.items():
        if p['freeze'] or (p['variant']=='registered_drawer' and k not in seen):continue
        opt=seen.get(k,{}).get('variant',prev.get(k,{}).get('variant',p['variant']))
        d=folder(k,opt);q=details(k,opt)
        problems=reasons(k,q) if q else []
        if k in prev and problems and prev[k].get('issues')!=problems and prev[k]['worker']==q['worker']:
            warning='待修。'+'、'.join(problems)+'。'+note(k)
            def mark_pair(row,w=warning,issues=problems):
                row['conveyor_note']=w
                row['qa'].update(site=False,note=w,reasons=list(dict.fromkeys(row['qa'].get('reasons',[])+issues)))
            def mark_share(row,w=warning):row['graspReview']=w
            first[k]=(mark_pair,{});second[k]=(mark_share,{})
            prev[k]['issues']=problems
            continue
        if q is None or reasons(k,q) or not (d/'video.json').exists() or (k in prev and prev[k]['worker']==q['worker'] and not prev[k].get('issues')):continue
        if load(d/'video.json')['motion']!=q['worker']:continue
        first[k],second[k],prev[k]=prepare(k,opt,d,q)
    if first:
        frozen=[k for k,r in plan.items() if r['freeze']]
        one_media_page(P,first,frozen,False);one_media_page(S,second,frozen,True)
        pub.compress(S.with_suffix('.zip'),[(S,S.name)]);save(accepted,prev)
    report();print('installed',len(first),'cumulative',len(prev),flush=True)
if __name__=='__main__':
    with (B/'publish.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()

    from page_verdicts import run as write_status
    write_status()
