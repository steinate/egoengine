"""Publish the validated clips, preserving the previous video for unresolved tasks."""
from pathlib import Path
from collections import Counter
import json,mmap,hashlib,base64,tempfile,os,zipfile,sys,html,subprocess
from variants import selection_order
from compose import base,art,sha
from archive_poses import archive_poses, archive_cameras
def read(p):return json.loads(p.read_text())
def tag(data,name):
    marker=f'id="{name}">'.encode();s=data.find(marker);assert s>=0,name
    s+=len(marker);e=data.find(b'</script>',s);assert e>=s;return s,e
def state(k,v):
    c=base/v/(k+'.json');g=base/'gates'/v/(k+'.json')
    if not (c.is_file() and g.is_file()):return None
    c,g=read(c),read(g);assert c['sha256']==g['sha']
    crossed=len({f for seq in c['cross'].values() for f,_ in seq})
    no_support=sum(len(e['missing_patch' if e['action']=='push' else 'missing_opposition']) for e in c['events'])
    deep=sum(sum(b-a+1 for a,b in e['penetration']) for e in g['events'])
    tab=sum(sum(b-a+1 for a,b in seq) for seq in g['table'].values())
    early=sum(e['early_motion'] is not None for e in g['events'])
    return dict(motion=c['sha256'],finger_cross_frames=crossed,unsupported_event_frames=no_support,target_penetration_event_frames=deep,table_frames_summed_over_hands=tab,early_motion_events=early,joint_limit_frames=g['joints']['frames'])
def issues(s):
    labels=['指间相交','握持或推按接触不足','穿目标物','穿桌面','接触建立晚于起动','关节超限']
    return [t for t,n in zip(labels,list(s.values())[1:]) if n]
def main():
    downloads=Path.home()/'Downloads';page=downloads/'InternData-A1-90项操作对照-分享版.html';bundle=page.with_suffix('.zip')
    specs=read(base/'inventory.json');pours=read(art/'a1-pour-wrap-review/release.json')
    visibility=read(base/'pad_visibility.json') if (base/'pad_visibility.json').exists() else {}
    ledger={};updates={};results={p.parent.name:read(p) for p in (base/'passive').glob('*/result.json')}
    for k,r in specs.items():
        old=state(k,'before');vs={v:st for v in (*selection_order(k),'anchor') if (st:=state(k,v))}
        if k in pours:
            # The dedicated exterior CAD audit records more than one patch per pad,
            # independently verified against the exact Worker already embedded.
            assert old['motion']==pours[k]['worker_sha256']
            old=dict(old,unsupported_event_frames=0);vs['before']=old
        best=min(vs,key=lambda v:(vs[v]['finger_cross_frames']>0,len(issues(vs[v])),vs[v]['target_penetration_event_frames']+vs[v]['unsupported_event_frames']+vs[v]['table_frames_summed_over_hands']+vs[v]['joint_limit_frames']))
        zero=[v for v in vs if vs[v]['finger_cross_frames']==0]
        d=base/'released'/k
        rendered=read(d/'verified.json')['variant'] if (d/'video.json').exists() else None
        valid=next((v for v in vs if not issues(vs[v])),None)
        display='before';status='保留原片 · 待修';p=results.get(k)
        if not issues(old):status='原片通过抓握几何复验'
        elif rendered and rendered in vs and not issues(vs[rendered]) and (p is None or (p['result']['passed'] and p['worker_sha256']==vs[rendered]['motion'])):
            check=read(d/'video.json');assert sha(d/'triplet.mp4')==check['sha'] and vs[rendered]['motion']==read(d/'config.json')['worker_sha256']
            display=rendered;updates[k]=d/'triplet.mp4';status='已替换 · 抓握几何通过'
        if p and not p['result']['passed']:status='保留原片 · 无驱动试验待修'
        elif valid and not rendered and valid!='before':status='保留原片 · 待成片复核'
        note='';force='未做无驱动试验'
        if p:
            same=p['worker_sha256']==vs[display]['motion']
            force=('本片' if same else '候选动作')+'无驱动试验'+('通过' if p['result']['passed'] else '未通过')
        why=issues(vs[best]);note=status+'；'+force
        if display=='parcel_glide':
            note+='；已平滑传送带接触和抬起时的肩、肘和腕，逐帧复核 106 帧对向握持'
        if display=='outward_push':
            status='已替换 · 内侧推门几何通过'
            probe=read(d/'config.json')['directional_test']['passive_hinge']['0.35kg-hand1']
            note=f"{status}；单自由度无驱动推门 {probe['final_delta_deg']}°，参考 29.26°；末段袖口遮住部分指尖"
        if p and p['result']['passed']:
            res=p['result'];note+=f"（实际 {res['achieved']} {res['unit']}，原轨迹 {res['requested']} {res['unit']}）"
        if r['view']=='aligned':note+='；数据集记录机位为外部视角'
        elif 'top camera' in r['input']['convention']:note+='；数据集记录机位为俯视'
        if k in ('open_the_microwave_right_arm','pick_the_priced_item'):note+='；部分抓握帧看不全手指，请切换正面对照'

        view_check=visibility.get(k)
        if view_check:
            assert view_check['motion_sha256']==vs[display]['motion'],k
            if view_check['outside_frames']:
                spans='、'.join(str(a) if a==b else f'{a}–{b}' for a,b in view_check['intervals'])
                note+=f"；交互指垫中心在原机位出画 {view_check['outside_frames']} 帧，可切换正面"
                if k=='watering_plants_left_arm':note+=f"（第 {spans} 帧，从 0 起）"
        if status.startswith('保留'):
            note+='；候选复验 '+('、'.join(why) if why else '抓握几何通过')
        ledger[k]=dict(name=r['name'],frames=r['frames'],episode=r['episode'],published_variant=display,status=status,note=note,original=old,best_geometry_variant=best,best_geometry=vs[best],geometry_pass_variant=valid,zero_intersection_variant=(zero[0] if zero else None),unresolved=why,passive=p,view_check=view_check,variants=vs)
    with (downloads/'InternData-A1-三视角同步审阅.html').open('rb') as baseline,mmap.mmap(baseline.fileno(),0,access=mmap.ACCESS_READ) as baseline_data,page.open('rb') as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as data,tempfile.TemporaryDirectory(dir=str(base)) as tmp:
        s,e=tag(baseline_data,'refits');baseline_rows=json.loads(baseline_data[s:e]);baseline_shas={}
        start,end=tag(data,'data');rows=json.loads(data[start:end]);assert len(rows)==len(ledger)==90;edits=[]
        for row in rows:
            k=row['key'];row['graspReview']=ledger[k]['note']
            a,b=tag(data,'media-'+k)
            if k in updates:
                edits.append((a,b,base64.b64encode(updates[k].read_bytes())))
            else:
                if k in pours:
                    target=art/'a1-pour-wrap-review'/str(pours[k]['candidate'])/k/'triplet.mp4'
                    assert sha(target)==pours[k]['triplet_sha256'];raw=base64.b64encode(target.read_bytes())
                else:
                    i,j=tag(baseline_data,('refitted-' if baseline_rows[k]['updated'] else 'media-')+k);raw=baseline_data[i:j]
                baseline_shas[k]=hashlib.sha256(raw).hexdigest()
                if raw!=data[a:b]:edits.append((a,b,raw))
        edits.append((start,end,json.dumps(rows,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c').encode()))
        line=b"$('timeline').max=x.frames-1;";pos=data.find(line);assert pos>=0
        old_label="textContent='质检'+x.status".encode(); label_pos=data.find(old_label)
        if label_pos>=0:edits.append((label_pos,label_pos+len(old_label),"textContent='原版综合质检'+x.status".encode()))
        if b'x.graspReview' not in data[:pos]:edits.append((pos,pos,b"if(x.graspReview)$('notice').textContent+=' | '+x.graspReview;"))
        old_notice=b"if(x.graspReview)$('notice').textContent+=' | '+x.graspReview;"
        idx=data.find(old_notice)
        if idx>=0:
            edits.append((idx,idx+len(old_notice),b"if(x.graspReview)$('notice').textContent=x.graspReview+' | '+$('notice').textContent;"))
        suffix="+' 项任务';".encode()
        header=data.find(b"$('summary').textContent=");idx=data.find(suffix,header,header+450)
        if idx>=0:
            header_count="+' 项任务 · '+entries.filter(x=>/^(已替换|原片通过)/.test(x.graspReview||'')).length+' 项通过本轮抓握几何复验';".encode()
            edits.append((idx,idx+len(suffix),header_count))
        dest=Path(tmp)/page.name
        with dest.open('wb') as out:
            prev=0
            for a,b,content in sorted(edits):out.write(data[prev:a]);out.write(content);prev=b
            out.write(data[prev:])
        with dest.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
            for row in rows:
                k=row['key'];a,b=tag(m,'media-'+k)
                if k in updates:assert hashlib.sha256(base64.b64decode(m[a:b],validate=True)).hexdigest()==sha(updates[k])
                else:
                    assert hashlib.sha256(m[a:b]).hexdigest()==baseline_shas[k]
        arc=Path(tmp)/bundle.name
        with zipfile.ZipFile(arc,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:z.write(dest,page.name)
        with zipfile.ZipFile(arc) as z:assert z.testzip() is None
        os.replace(arc,bundle);os.replace(dest,page)
    (base/'ledger.json').write_text(json.dumps(ledger,indent=2,ensure_ascii=False))
    manifests=archive_poses(base,ledger)
    archive_cameras(base,ledger)
    cfgzip=downloads/'InternData-A1-抓握专项-配置与逐帧复验.zip';temporary=base/'release-configs.tmp'
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=3,strict_timestamps=False) as z:
        z.writestr('使用说明.txt','网页对应的骨骼序列位于 poses/published/任务名/worker.npz。相应 config.json 标识源 episode、相机和动作校验值。poses/candidate 保存几何复验所列的候选动作，可能仍有失败帧。\n在保有原场景、机器人录像和 Isaac Sim 4.1 的服务器解压本包。使用已部署的绝对资产路径运行以下命令，将任务名及输出路径替换为实际值。\npython3 solver/replay_saved.py . TASK --run /mnt/data/pengjiaqi/egoengine-workspace/run --output /path/to/output\n加 --check 可先检查输入。每条生成数据集机位和固定正面两份与机械臂的对照视频。\n')
        z.write(base/'ledger.json','ledger.json');z.write(base/'inventory.json','inventory.json')
        for name,(variant,digest) in manifests.items():
            for fn in ('config.json','worker.npz'):
                z.write(base/'poses'/name/fn,'poses/'+name+'/'+fn)
        for f in (base/'cameras').rglob('*'):
            if f.is_file():z.write(f,str(f.relative_to(base)))
        z.write(Path(__file__).resolve().parents[1]/'a1-basic-review/quality/dynamic_passive.py','solver/dynamic_passive.py')
        if visibility:z.write(base/'pad_visibility.json','pad_visibility.json')
        for test_dir in ('force_trials','free_trials'):
            for p in (base/test_dir).glob('*/*/result.json'):z.write(p,str(p.relative_to(base)))
        for f in Path(__file__).parent.glob('*.py'):z.write(f,'solver/'+f.name)
        for k,r in ledger.items():
            for v in set(['before',r['best_geometry_variant'],r['published_variant']]):
                for f in [base/v/(k+'.json'),base/'gates'/v/(k+'.json')]:
                    if f.is_file():z.write(f,str(f.relative_to(base)))
            if k in updates:
                d=base/'released'/k
                for f in [d/'config.json',d/'worker.npz',d/'video.json',*d.glob('*/extrinsics.npz'),*d.glob('*/input.json'),*d.glob('*/render.json')]:
                    z.write(f,str(f.relative_to(base)))
        for p in (base/'passive').rglob('*.json'):z.write(p,str(p.relative_to(base)))
    with zipfile.ZipFile(temporary) as z:assert z.testzip() is None
    os.replace(temporary,cfgzip)
    rows=[]
    for k,r in ledger.items():
        v=r['best_geometry_variant'];g=read(base/'gates'/v/(k+'.json'));c=read(base/v/(k+'.json'))
        detail=[]
        def runs(points):
            groups=[]
            for n in sorted(set(points)):
                if groups and groups[-1][-1]==n-1:groups[-1].append(n)
                else:groups.append([n])
            return '、'.join(str(p[0]) if len(p)==1 else f'{p[0]}–{p[-1]}' for p in groups)
        for e in c['events']:
            miss=e['missing_patch' if e['action']=='push' else 'missing_opposition']
            target=specs[k]['windows'][e['index']]
            name=str(target.get('object') or target.get('link') or ('布料顶点 '+str(target.get('vertex'))))
            if miss and k not in pours:detail.append(f"{name} {'左手' if e['side']=='L' else '右手'} 缺少接触的帧 {runs(miss)}")
            event=g['events'][e['index']]
            if event['penetration']:detail.append(f"{name} 穿透帧 "+runs([n for a,b in event['penetration'] for n in range(a,b+1)]))
            if event['early_motion'] is not None:detail.append(f"{name} 先动于第 {event['early_motion']} 帧")
        for side,segments in g['table'].items():
            if segments:detail.append(side+' 手穿桌面帧 '+runs([n for a,b in segments for n in range(a,b+1)]))
        if g['joints']['frames']:detail.append(f"关节超限 {g['joints']['frames']} 帧")
        fields=[r['name'],r['status'],r['original']['finger_cross_frames'],r['best_geometry']['finger_cross_frames'],'、'.join(r['unresolved']) or '几何通过',r['note'].split('；')[1], '。'.join(detail)]
        cells='<td><a href="'+html.escape(page.name)+'#'+html.escape(k)+'">'+html.escape(fields[0])+'</a></td>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in fields[1:]);rows.append('<tr>'+cells+'</tr>')
    report=downloads/'InternData-A1-90项抓握复验.html'
    active=sum(not r['status'].startswith('保留') for r in ledger.values())
    passive_tests=[r['passive'] for r in ledger.values() if r['passive']]
    summary=f'<p>{active} 项的当前视频通过抓握几何复验，{90-active} 项保留原片并列出原因。{len(passive_tests)} 项进行了关闭物体驱动的独立试验，{sum(bool(p["result"]["passed"]) for p in passive_tests)} 项通过。点击任务名可打开对应录像。</p>'
    report.write_text('<!doctype html><meta charset=utf-8><title>InternData-A1 抓握复验</title><style>body{font:16px system-ui;color:#16382e;margin:3vw}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:left}th{position:sticky;top:0;background:#eff5ef}</style><h1>90 项抓握复验</h1>'+summary+'<p>指间相交按每个时间点计一次。几何复验覆盖左右手网格、交互段指垫支持、目标和桌面穿透、起动时机以及关节总角限位。网页状态对应当前成片，后两项几何结果对应候选动作。几何接触容差为 3.5 mm。刚体深穿透按至少 4 mm 且持续 3 帧记录，桌面按 6 mm 且持续 4 帧记录。无驱动试验使用带重力和摩擦的指节凸包模型。</p><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in ['任务','分享网页状态','原片指间相交帧','所列候选相交帧','所列候选尚存问题','物理试验','问题定位（从第 0 帧起）'])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table>')
    print(Counter(r['status'] for r in ledger.values()),flush=True)
if __name__=='__main__':
    main()
    # Scene registration is evaluated against a different USD stage than the original hand-only audit.
    drawer=art/'a1-drawer-register'
    if (drawer/'published.json').is_file():
        import subprocess
        receipt=read(drawer/'published.json')
        assert receipt['stage']==sha(drawer/'replay.usda') and receipt['video']==sha(drawer/'triplet.mp4')
        scripts=Path(__file__).resolve().parents[1]/'a1-drawer-register'
        for name in ['publish.py','archive.py']:subprocess.run([sys.executable,scripts/name],check=True)


    # Reapply user approval only for the exact reviewed media after rebuilding the galleries.
    scripts=Path(__file__).resolve().parents[1]
    slice_motion=base/'released/pick_ham_sandwich_on_conveyor/worker.npz'
    receipt=art/'a1-slice-pinch/shoulder/pad_probe.json'
    if receipt.is_file() and slice_motion.is_file() and read(receipt)['worker_sha256']==sha(slice_motion):
        subprocess.run([sys.executable,scripts/'a1-slice-pinch/publish.py'],check=True)
    elif (Path.home()/'Downloads').joinpath('InternData-A1-已验收任务/01-从传送带取包裹-61458e99/approval.json').is_file():
        subprocess.run([sys.executable,scripts/'a1-parcel-smooth/mark_review.py'],check=True)

    water=[]
    for side in ('left','right'):
        key=f'pour_water_{side}_arm'
        handle=art/'a1-handle-wrap'/key
        if (handle/'published.json').is_file():
            receipt=read(handle/'published.json')
            assert receipt['worker']==sha(handle/'worker.npz') and receipt['triplet']==sha(handle/'triplet.mp4')
            water.append(key)
    if water:
        import subprocess
        subprocess.run([sys.executable,scripts/'a1-handle-wrap/publish.py',*water],check=True)

    # Restore the per-task, reviewed pouring poses after their earlier baselines.
    ordered=art/'a1-ordered-pour'
    if (ordered/'published.json').is_file():
        for receipt in read(ordered/'published.json'):
            task_dir=ordered/receipt['key']
            assert receipt['worker']==sha(task_dir/'worker.npz') and receipt['triplet']==sha(task_dir/'triplet.mp4')
        subprocess.run([sys.executable,scripts/'a1-ordered-pour/publish.py'],check=True)
