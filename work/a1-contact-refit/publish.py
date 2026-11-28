"""Publish synchronized baseline/refit pairs and an exact per-task replay kit."""
import base64,collections,hashlib,importlib.util,io,json,os,shutil,sys,zipfile
import numpy as np
from pathlib import Path
from media import cache,orig,audit,rows,read,sha
work=Path(__file__).resolve().parent
dest=Path.home()/'Downloads';stage=cache/'publication';stage.mkdir(exist_ok=True)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
qa=module('frame_review',work.parent/'a1-grasp-audit/report.py')
viewer=module('refit_viewer',work/'viewer-build.py')
old_report=cache/'baseline.json'
if not old_report.is_file():shutil.copy2(dest/'InternData-A1-90项三视角质检.json',old_report)
base_rows={r['key']:r for r in read(old_report)['tasks']};assert len(base_rows)==90
levels={'不通过':0,'待复核':1,'通过':2}
cols=['穿目标表面','穿桌面','穿机身','物体先动','肘内偏','躯干包络']
def candidates(row):
    k=row['key'];old=base_rows[k];found=[];all_scores=[]
    for d in sorted(cache.glob('a1-contact-refit*')):
        location=d/'scores'/(k+'.json')
        if not location.exists():continue
        score=read(location);all_scores.append(score)
        folder=d/'review'/k
        if not (folder/'checked.json').exists():continue
        screen=read(folder/'checked.json')
        if score['rejections'] or screen['rejections']:continue
        cfg=read(folder/'config.json');qa.root=d
        witness=old['frame']
        if k=='sort_the_rubbish_1l2r':witness=432
        if k=='pick_the_package_on_conveyor':witness=406
        if k=='heat_the_food_in_the_microwave':witness=116
        note=old['visual']
        if k=='sort_the_rubbish_1l2r':note='在第一次问题起动帧，右手已到达红色柱状物体；正面可对照持物手与另一只手。'
        if k=='pick_the_package_on_conveyor':note='正面可辨左肘及抬起的包裹。中栏仍有部分手指被袖口挡住。'
        if k=='heat_the_food_in_the_microwave':note='可在此帧核对右手接近食物的时序。请结合后段的机身交叉区间检查推入动作。'
        current=qa.build(dict(row,config=cfg),old['id'],str(witness)+' '+note,{k:{'sha256':screen['hash']}},folder/'triplet.mp4')
        # Old manual observations describe reference frames; explicit time labels avoid misattribution.
        if note==old['visual']:current['visual']='对照复查位置（修复前观察）　'+note
        if levels[current['status']]<levels[old['status']]:continue
        oldfail={i['tag'] for i in old['issues'] if i['status']=='不通过'}
        newfail={i['tag'] for i in current['issues'] if i['status']=='不通过'}
        if newfail-oldfail:continue
        priority=(levels[current['status']],-len(newfail),score['before']['物体先动']-score['after']['物体先动'],score['net_reduced_frames'],-score['smoothness'][1]['arm_jerk'][1])
        found.append((priority,d,current,cfg,score,screen))
    return max(found,key=lambda x:x[0]) if found else None,all_scores
def snapshot(path,html):
    tmp=path.with_suffix('.refit-tmp.html');tmp.write_text(html);os.replace(tmp,path)
def publish(install):
    media={};releases={};index=[];chosen={};pictures={};current=[];inventory={};scorelist=[]
    for row in rows.values():
        k=row['key'];sel,scores=candidates(row);base=base_rows[k];reason=''
        if sel:
            _,d,check,cfg,score,screen=sel;folder=d/'review'/k;native=d/'smooth'/k
            media[k]=folder/'triplet.mp4';picture=folder/'review.jpg';updated=True;version=d.name
        else:
            check=base;cfg=row['config'];score=None;native=cache/'original'/k;picture=audit/'tiles'/(k+'.jpg');updated=False;version='baseline'
            reasons=sorted({v for t in scores for v in t['rejections']})
            reason='候选未通过替换检查。'+('主要阻因包括'+'、'.join(reasons[:4])+'。' if reasons else '保留已展出的动作。')
        assert sha(native/'worker.npz')==cfg['motion']['sha256']
        if updated:
            source_worker=cache/'original'/k/'worker.npz'
            assert sha(source_worker)==row['config']['motion']['sha256']
            before_patch=cache/'patch-metrics'/(k+'--baseline.json')
            after_patch=cache/'patch-metrics'/(k+'--'+version+'.json')
            if before_patch.is_file() and after_patch.is_file():
                before_surface,after_surface=read(before_patch),read(after_patch)
                assert before_surface['worker_sha256']==sha(source_worker)
                assert after_surface['worker_sha256']==cfg['motion']['sha256']
                cfg['refit']['contact_surface_samples']={'before':before_surface['events'],'after':after_surface['events']}
            with np.load(source_worker) as oldz, np.load(native/'worker.npz') as newz:
                assert set(oldz.files)==set(newz.files)
                assert all(np.array_equal(oldz[name],newz[name]) for name in newz.files if name!='local')
                baseline,latest=oldz['local'],newz['local']
                joints=np.flatnonzero(np.any(baseline!=latest,axis=(0,2,3))).astype('i4')
                patched=baseline.copy();patched[:,joints]=latest[:,joints]
                assert np.array_equal(patched,latest)
                patch=cache/'pose-patches'/(k+'.npz');patch.parent.mkdir(exist_ok=True)
                np.savez_compressed(patch,joint_indices=joints,local=latest[:,joints])
                cfg['refit']['saved_joint_solution']={'file':'joint-solution.npz','sha256':sha(patch),'source_worker_sha256':sha(source_worker),'local_matrix_sha256':hashlib.sha256(latest.tobytes()).hexdigest(),'frames':len(latest),'joints':len(joints)}
        if cfg['motion'].get('file')!='worker.npz':cfg=dict(cfg,motion=dict(cfg['motion'],file='worker.npz'))
        current.append(check);tags=list(dict.fromkeys(i['tag'] for i in check['issues']))
        releases[k]=dict(updated=updated,status=check['status'],reasons=tags,reason=reason,score=score,config=cfg if updated else None)
        index.append(dict(key=k,name=row['name'],recorded_view=row['recorded_view'],status=check['status'],frames=row['frames'],updated=updated,version=version,worker_sha256=cfg['motion']['sha256']))
        chosen[k]=(native,cfg)
        pictures[k]=base64.b64encode(picture.read_bytes()).decode()
        baseline_score=read(cache/'a1-contact-refit/scores'/(k+'.json'));scorelist.append(dict(key=k,before=baseline_score['before'],after=score['after'] if updated else baseline_score['before'],dynamics=score['smoothness'] if updated else [baseline_score['smoothness'][0]]*2))
        inventory[k]={'updated':updated,'version':version,'status':check['status'],'reasons':tags,'replacement_blocker':reason}
    (stage/'selected.json').write_text(json.dumps(inventory,indent=2,ensure_ascii=False));(stage/'metrics.json').write_text(json.dumps(scorelist,ensure_ascii=False))
    pages=dest if install else stage
    # Preserve the previous review as an explicit reference with its original zero-based evidence frames.
    base_title='InternData-A1-90项三视角质检'
    hist=dest/(base_title+'-修复前.html')
    if install and not hist.exists():
        text=(dest/(base_title+'.html')).read_text().replace('三视角同步审阅.html?frame=', '三视角同步审阅.html?version=baseline&frame=')
        snapshot(hist,text)
    data=dict(fps=30,frame_base=0,tasks=current,version='接触与整臂优化',release=inventory)
    (pages/(base_title+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=1))
    template=(work.parent/'a1-grasp-audit/report.html').read_text()
    template=template.replace('<section class="filters"', '<details class="method"><summary>本轮动作修正与复现</summary><p>90 项均复算；'+str(len(media))+' 项采用经复验的动作。验收沿用原阈值。动作文件、机位和每任务配置见<a href="InternData-A1-接触修复复现包.zip">复现包</a>。<a href="'+hist.name+'">查看修复前质检</a>。</p><p>速度、角加速度及角加加速度以 30 fps 的局部关节旋转计算，同时检查 P95、P99、峰值。距离及碰撞依据原生 Worker 蒙皮独立复算。第一人称由原始机位决定。</p></details><section class="filters"')
    figures={key:(sum(r['before'][key] for r in scorelist),sum(r['after'][key] for r in scorelist)) for key in cols}
    by_task=[r['dynamics'] for r in scorelist if inventory[r['key']]['updated']]
    jerk=[float(np.median([sides[j]['arm_jerk'][1] for sides in by_task])) for j in (0,1)] if by_task else [0,0]
    line='，'.join(name+' '+str(a)+' → '+str(b) for name,(a,b) in figures.items())
    summary='<p>按同一阈值统计的交互事件帧数（修复前 → 网页当前版本）　'+line+'。左右手和多段交互分别计数。</p>'
    summary+=f'<p>采用新动作的 {len(by_task)} 项中，逐任务手臂角加加速度 P99 的中位数从 {jerk[0]:.3f} 降至 {jerk[1]:.3f} °/帧³。物体按记录轨迹重放，此处检查几何和时序，抓握力与无驱动负载需另测。</p>'
    template=template.replace('第一人称由原始机位决定。</p></details>','第一人称由原始机位决定。</p>'+summary+'</details>')
    template=template.replace("show();\n</script>", """show();
const jump=decodeURIComponent(location.hash.slice(1));const match=rows.find(r=>r.key===jump);
if(match){status='全部';cat=match.cat;$('#query').value=match.key;show();document.querySelector('article details')?.setAttribute('open','')}
</script>""")
    jstext=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    snapshot(pages/(base_title+'.html'),template.replace('__DATA__',jstext).replace('__PICTURES__',json.dumps(pictures,separators=(',',':'))))
    viewer.make_viewer(list(rows.values()),releases,media,orig,pages/'InternData-A1-三视角同步审阅.html')
    kit=pages/'InternData-A1-接触修复复现包.zip';tmp=kit.with_suffix('.work.zip')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr('index.json',json.dumps(index,ensure_ascii=False,indent=1));z.write(work/'replay_release.py','replay_release.py');z.write(work.parent.parent/'human_pair/refit_worker.py','solver/refit_worker.py');z.write(stage/'metrics.json','metrics.json')
        z.write(work/'verify_bundle.py','verify_bundle.py')
        proof=cache/'replay-proof/proof.json'
        if proof.is_file() and read(proof)['views']['tasks']['worker_sha256']==chosen['pick_the_package_on_conveyor'][1]['motion']['sha256']:
            z.write(proof,'proof/pick_the_package_on_conveyor.json')
        from source_receipts import write as write_snapshot
        write_snapshot(z,[c for _,c in chosen.values()])
        for p in work.glob('*.py'):z.write(p,'solver/'+p.name)
        for p in [work/'rules.json',work/'offline.sh',work/'REPLAY.txt']:z.write(p,p.name)
        for row in rows.values():
            k=row['key'];p,cfg=chosen[k];pre='tasks/'+k+'/';z.writestr(pre+'config.json',json.dumps(cfg,ensure_ascii=False,indent=1));z.write(p/'worker.npz',pre+'worker.npz')
            for version in ('baseline', inventory[k]['version']):
                witness=cache/'patch-metrics'/(k+'--'+version+'.json')
                if releases[k]['updated'] and witness.is_file():z.write(witness,pre+'surface-contact-'+version+'.json')
            if releases[k]['updated']:z.write(cache/'pose-patches'/(k+'.npz'),pre+'joint-solution.npz')
            if (p/'corrections.npz').exists():z.write(p/'corrections.npz',pre+'corrections.npz')
            for v in (row['recorded_view'],'front'):
                assert sha(p/v/'extrinsics.npz')==cfg['views'][v]['camera_sha256']
                z.write(p/v/'extrinsics.npz',pre+v+'/extrinsics.npz')
                if (p/v/'render.json').exists():z.write(p/v/'render.json',pre+v+'/render.json')
    os.replace(tmp,kit)
    print('adopted',len(media),'states',collections.Counter(r['status'] for r in current))
    for j in cols:print(j,sum(d['before'][j] for d in scorelist),sum(d['after'][j] for d in scorelist))
if __name__=='__main__':publish('--install' in sys.argv)
