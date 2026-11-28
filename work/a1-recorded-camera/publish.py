"""Package the verified, matching robot and human recordings as one offline page."""
from pathlib import Path
import base64,hashlib,json,os,sys,zipfile,re
from collections import Counter
from html import escape
root=Path('/Users/steinate/Documents/Codex/artifacts/a1-recorded-camera')
download=Path('/Users/steinate/Downloads')
categories={'basic_tasks':'基础操作','articulation_tasks':'关节机构操作','pick_and_place_tasks':'抓取与放置','long_horizon_tasks':'长程操作'}
names={'arrange_the_tableware':'摆放餐具','close_the_electriccooker':'合上电饭锅','close_the_laptop':'合上笔记本','close_the_microwave':'关微波炉门','close_the_package':'合上包装箱','close_the_pot':'盖锅盖','close_the_trashcan':'关垃圾桶','collect_the_shoes':'收拢鞋子','flip_the_package_on_conveyor':'翻转传送带上的包裹','fold_short_pants':'叠短裤','fold_short_shirts':'叠短袖','fold_towels':'叠毛巾','hang_the_cup_on_rack':'把杯子挂上杯架','heat_the_food_in_the_microwave':'用微波炉加热食物','insert_the_flower_in_vase':'把花插进花瓶','insert_the_markpen_in_penholder':'把记号笔插进笔筒','open_the_laptop':'打开笔记本','open_the_microwave_from_scratch':'从初始状态打开微波炉','open_the_microwave':'开微波炉门','open_the_pot':'揭锅盖','open_the_trashcan':'打开垃圾桶','organize_the_alarm_clocks':'整理闹钟','organize_the_brushes':'整理画笔','organize_the_colorful_cups':'整理彩色杯子','organize_the_glues_language':'按指令整理胶水','organize_the_teaboxes_language':'按指令整理茶盒','pack_in_objects':'装箱','pick_ham_sandwich_on_conveyor':'从传送带取火腿三明治','pick_the_package_on_conveyor':'从传送带取包裹','pick_the_priced_item':'按价格挑选物品','pour_Baijiu':'倒白酒','pour_redwine':'倒红酒','pour_water':'倒水','pull_the_storagefurniture':'拉开抽屉','push_the_storagefurniture':'推回抽屉','recovery_pick_objects':'恢复抓取','rotate_the_left_hearth':'转左炉灶旋钮','rotate_the_right_hearth':'转右炉灶旋钮','single_pick':'单臂抓取','sort_the_rubbish':'垃圾分类','sort_the_table_waste':'整理桌上废弃物','sort_the_tray_on_rack':'整理架上的托盘','stack_a_beef_sandwich':'叠牛肉三明治','stack_the_boxes':'堆叠箱子','store_the_toothbrushes':'收纳牙刷','watering_plants':'给植物浇水'}
grip_parts={
    'pour_Baijiu':'白酒瓶上段圆柱外壁','pour_redwine':'醒酒器外侧瓶颈','hang_the_cup_on_rack':'杯把',
    'organize_the_colorful_cups':'无把杯杯壁','pour_water':'竖直壶柄中段','watering_plants':'浇水壶提手',
    'insert_the_flower_in_vase':'花茎','insert_the_markpen_in_penholder':'记号笔笔杆',
    'organize_the_brushes':'画笔笔杆','arrange_the_tableware':'餐刀刀柄、餐叉叉柄',
    'store_the_toothbrushes':'牙刷柄、牙膏管身','organize_the_glues_language':'胶水瓶身',
}
def title(k):
    prefix=next((n for n in sorted(names,key=len,reverse=True) if k==n or k.startswith(n+'_')),None)
    if not prefix:return k
    s=k[len(prefix):].strip('_')
    for a,b in [('counterclockwise','逆时针'),('clockwise','顺时针'),('left_arm','左手'),('right_arm','右手'),('left_right','左→右'),('right_left','右→左'),('bottom','下层'),('middle','中层'),('top','上层'),('part1','阶段 1'),('part2','阶段 2')]:s=s.replace(a,b)
    return names[prefix]+(' · '+s.replace('_',' · ') if s else '')
read=lambda p:json.loads(p.read_text())
rows=[r for r in read(root/'tasks.json') if r.get('has_prior')]
out=download/'InternData-A1-A基础操作-机械臂与人手对照.html'
default_release=root.parent/'a1-joint-replan'
pointer=root.parent/'a1-current-worker-release.json'
if pointer.exists():
    default_release=root.parent/read(pointer)['directory']
selected_release=Path(os.environ.get('A1_JOINT_ROOT',default_release))
if '--joint-staging' in sys.argv:
    out=selected_release/'机械臂与人手对照.html'
cal=download/'InternData-A1-逐帧头部相机外参.zip'
def calibration():
    with zipfile.ZipFile(cal.with_suffix('.zip.tmp'),'w') as z:
        doc='InternData-A1 | 640 × 360\nTranslation: metres. Column vectors. T_world_from_camera_cv maps from optical camera (+X right, +Y down, +Z forward) into the original simulation world. T_camera_cv_from_world is its inverse. T_world_from_camera_usd uses +Y up and −Z forward. K_fx_fy_cx_cy is per-frame [fx,fy,cx,cy] in output pixels. timestamp_s is seconds. Use frame_index to match the two panels in the HTML. input.json records the exact sources, first matrix and any independent cross-check.\n'
        zh='每个目录对应一项任务，保留左右手、层位、方向和分段。目录内是数据集记录的头部机位，worker-eyes 子目录为从人物双眼补渲染的独立机位。浇水和倒红酒任务的 inspection-view 子目录为固定侧上方观察机位。所有机位共享发布帧索引和时间戳。\n外参采用列向量，平移单位米。T_world_from_camera_cv 把相机坐标转换到场景世界坐标；T_camera_cv_from_world 把世界坐标转换到相机坐标。OpenCV 相机轴为右、下、前。T_world_from_camera_usd 使用 USD 相机轴，抬头方向 +Y、前向 −Z。内参 K_fx_fy_cx_cy 按 640 × 360 表示，依次为 fx、fy、cx、cy。源录像可有不同的原生尺寸和容器帧率，网页按 episode 的时间轴同步。\n例：np.load("任务名/extrinsics.npz")["T_world_from_camera_cv"][0] 是第 0 帧的相机到世界矩阵。每个 input.json 给出原始文件、所用字段或坐标约定。\n'
        z.writestr('README.txt',zh+'\n'+doc)
        z.writestr('index.json',json.dumps([{'key':r['key'],'name':title(r['key']),'category':categories[r['category']],'release_revision':r['revision']} for r in rows],ensure_ascii=False,indent=1))
        for r in rows:
            p=root/'tasks'/r['key']
            for f in ['input.json','extrinsics.npz']:z.write(p/f,r['key']+'/'+f)
            for folder,label in [('eyes','worker-eyes'),('overview','inspection-view')]:
                view=root/folder/r['key']
                if (view/'extrinsics.npz').is_file() and (view/'input.json').is_file():
                    for f in ['input.json','extrinsics.npz']:z.write(view/f,r['key']+'/'+label+'/'+f)

    os.replace(cal.with_suffix('.zip.tmp'),cal)
if '--calibration' in sys.argv:
    calibration();print(cal);sys.exit()
views=read(root/'body-view.json')
joint_root=selected_release if '--joint-review' in sys.argv else None
reason_names={'joint envelope':'局部关节超限','world wrist motion':'手腕整体转动过快','eye registration':'头部位置偏移','contact mesh unavailable':'物体网格尚未核实','contact landmark displacement':'抓握期间指尖偏移','contact gap':'手指与物体之间存在间隙','exterior neck contact':'瓶颈外壁穿入或对握接触未达标','humeral twist':'上臂沿骨轴扭转超限','native component limits':'手臂或手指单轴超限','solid penetration':'手部穿入物体','opposed grasp duration':'拇指与其余手指的对握不够稳定','sleeve occlusion':'第二段操作被袖口遮挡','contact outside camera':'在现有机位中，接触点入镜不足一半时长'}
reason_names['five pad opposition']='五指对捏时长不足'
reason_names['shaft penetration']='杆身与手部几何相交'
reason_names['grasp approach side']='闭合时手掌越过了目标抓握部位，换侧动作仍待接触复核'
reason_names['sort camera framing']='抓握动作已更新，原始机位会裁切投放时的手或物体'
reason_names['sort review pending']='当前播放原版，按形状重解的动作仍有未通过的检查'
reason_names['microwave review pending']='原录像保留，本轮修复尚未通过'
reason_names['body refit pending']='当前显示上次发布的录像，新动作待躯干、抓握或画面复核'
reason_names.update({
    'front camera obstructed':'正面录像被场景挡住，此项暂只展示官方机位',
    'visible mesh artifact':'官方机位能看到人体网格内侧，遮住旋钮操作',
    'official hold crop':'官方机位连续至少半秒看不到参与操作的指垫，供诊断回放',
    'parcel contact pending':'翻包时手指仍会进入包裹，当前播放上次发布的录像',
    'toothbrush contact pending':'牙刷与牙膏的双手接触尚未同时通过，当前播放上次发布的录像',
    'watering view pending':'倾倒时袖子遮住壶柄，当前播放上次发布的录像',
})
def joint_status(key):
    dr=joint_root/'final'/key
    audit=read(dr/'verify.json');check=read(dr/'check.json')
    assert audit['metric_revision']==2 and audit['worker']==check['sha256'] and check['limits_ok']
    axes=read(dr/'axes.json');hum=read(joint_root/'humeral.json')[key]['after']
    assert axes['worker']==check['sha256'] and max(a['max_excess_deg'] for a in axes['after'].values())<=.1
    peak=max(x['peak_deg'] for x in hum.values());assert peak<=90.02
    release=read(joint_root/'release.json')[key]
    assert release['worker']==check['sha256'] and release['kinematic_reasons']==audit['reasons']
    reasons=release['kinematic_reasons']+release['visibility_reasons']+release.get('review_reasons',[])
    note=None
    if 'handle_validation' in audit:
        g=audit['handle_validation']['replanned']
        note='壶柄对握 '+str(g['opposed_frames'])+' / '+str(g['hold'])+' 帧'
    if 'can_validation' in audit:
        note='两次抓握形成对握的帧数分别为 '+'、'.join(str(g['opposed'])+' / '+str(g['frames']) for g in audit['can_validation'])
    site=audit.get('grasp_site_change')
    if site:
        side='右' if key!='sort_the_rubbish_1l2r' else '左'
        hold=site['surface_check']
        touches=hold.get('opposed_skin_frames',hold.get('patch_opposed',hold.get('opposed')))
        total=hold.get('hold_frames',hold.get('hold'))
        feature=site.get('asset_label','目标')
        note=f"抓握开始时掌心在{feature}{side}侧 {site['after']['palm_mm']:.0f} 毫米 · 对握 {touches}/{total} 帧"
    if audit.get('pour_feature'):
        site=audit['pour_feature'];contact=site['contact']
        note=f"{site['region']} · 拇指与其余手指对握 {contact['opposed']}/{contact['hold']} 帧 · 全程最大穿入估计 {contact['peak_inside_mm']:.1f} 毫米"
    pinch=audit.get('shaft_pinch')
    if pinch:
        note=f"拇指与其余四指分列杆身两侧 · 四指同时对捏 {pinch['all_four_opposed_frames']}/{pinch['hold_frames']} 帧"
    fold=audit.get('fold_visibility')
    if fold:
        note=f"左手可见 {fold['visible_frames']}/{fold['frames']} 帧 · 原布料顶点逐帧核对"
    opening=audit.get('microwave_visibility')
    if opening:
        note=f"右手与炉门同框 {opening['frames']-opening['hand_or_door_invisible']}/{opening['frames']} 帧 · 袖子遮住炉门的面积最高 {100*opening['max_sleeve_over_door_fraction']:.2f}%"
    door=audit.get('door_audit')
    if door:
        row=door['geometry'];verb={'rim':'门沿对握','handle':'把手对握','push':'门面推压'}[row['kind']]
        note=f"{door['status']} · {verb} {row['contact_frames']}/{row['hold']} 帧"
    sort_review=audit.get('sort_status')
    if sort_review and sort_review['published']:
        note=sort_review['bands']+f" · 各次持物对握率最低 {sort_review['min_opposed_fraction']:.1%} · 抓取物最大穿入 {sort_review['peak_target_depth_mm']:.1f} 毫米"
    identity=audit.get('object_identity')
    if identity:
        count=identity['native_thumb_and_two_fingers_within_3p5mm']
        total=identity['commanded_support_frames']
        note=f"先握可乐罐，再握透明瓶 · 持罐 {count}/{total} 帧拇指及至少两指距罐面不超过 3.5 毫米"
    posture=audit.get('posture')
    if posture:
        note="待用手已收回 · 桌面穿模 0 帧 · 镜头在外套和上衣外"
        if identity:
            note+=f" · 持罐 {identity['native_thumb_and_two_fingers_within_3p5mm']}/{identity['commanded_support_frames']} 帧三指贴近罐面"
    if audit.get('idle_arm_pass'):
        arms=audit['idle_arm_pass']['sides']
        single=next((side for side,arm in arms.items() if not arm['contacts']),None)
        if single:
            arm=arms[single];label='左' if single=='L' else '右'
            note=f"{label}手自然垂放 · 第一人称画外 {arm['tested_frames']}/{audit['frames']} 帧"
        else:
            count=sum(arm['tested_frames'] for arm in arms.values())
            note=(f"双手按交互时段参与 · 左右手累计 {count} 个待用帧在第一人称画外"
                  if count else "双手连续协作 · 保留原接触动作")
    body_contact = audit.get('body_contact')
    if body_contact and body_contact.get('replanned'):
        before = max(part['peak_mm'] for part in body_contact['before'].values())
        after = max(part['peak_mm'] for part in body_contact['after'].values())
        note += f" · 手和前臂进入躯干包络的最大深度 {before:.1f} → {after:.1f} 毫米"
        target=body_contact.get('target_contact',{}).get('events',[])
        if target:
            grip=[e['two_p95_mm'] for e in target if e['mode'] not in ('press','push')]
            if grip:
                label='布料抓点' if all(e['object']=='cloth' for e in target) else '目标表面'
                note+=f" · 持物时第二根手指到{label}的距离 P95 最高 {max(grip):.1f} 毫米"
    return dict(excluded_web_views=door.get('excluded_web_views',[]) if door else [],site=bool(site or posture or fold or pinch or opening or door or (sort_review and sort_review['published'])),target_framing=site.get('pad_in_frame') if site else None,note=note,humerus=round(peak,1),framing=release['in_frame_fraction'],reasons=[reason_names[r] for r in reasons],step=round(max(v['world_step_deg'] for v in audit['world_wrist'].values()),1),drift=round(audit['contact_p95_mm'],1),worker=audit['worker'])

meta=[]
payload=[]
camera_proof={}
if joint_root:
    reference=joint_root/'official-camera.json'
    if not reference.exists():reference=root.parent/'a1-camera-release/official-camera.json'
    camera_proof=read(reference)
    assert set(camera_proof)=={r['key'] for r in rows} and all(r['ok'] for r in camera_proof.values())
for r in rows:
    key=r['key'];extra=views[key]['full_body']
    p=root/('aligned' if extra else 'tasks')/key
    qa=joint_status(key) if joint_root else None
    original=p
    if joint_root:p=joint_root/'review'/p.relative_to(root)
    m=read(p/'input.json');v=read(p/'render.json');f=p/'pair.mp4'
    if qa:
        old=read(original/'render.json')
        expected = list(old['inputs'])
        expected[0] = qa['worker']
        correction = joint_root/'final'/key/'fixture-correction.json'
        if correction.is_file():
            fixture = read(correction)
            assert fixture['task'] == key and expected[2] in (fixture['previous_stage_sha256'], fixture['stage_sha256'])
            assert fixture['frames'] == v['frames'] and fixture['unchanged_trajectory_sha256']
            expected[2] = fixture['stage_sha256']
        assert v['inputs']==expected and read(original/'input.json')['frames']==v['frames']
    payload.append((key,f))
    alternate=extra or views[key].get('eye_alternate',False)
    wide=views[key].get('eye_alternate',False)
    detail=bool(joint_root and (joint_root/'review/detail'/key/'render.json').is_file())
    folders=(['eyes','overview'] if wide else ['eyes'] if alternate else [])+(['detail'] if detail else [])
    if camera_proof:
        assert camera_proof[key]['recorded_view']==('aligned' if extra else 'tasks')
        assert max(camera_proof[key]['max_abs_errors'].values())<1e-7
        assert camera_proof[key]['compared_extrinsics_sha256']==v['inputs'][1]
        alternate=wide=detail=False
        folders=[]
    for folder in folders:
        eye=(joint_root/'review' if joint_root else root)/folder/key;ev=read(eye/'render.json')
        if qa and folder!='detail':assert ev['inputs'][1:]==read(root/folder/key/'render.json')['inputs'][1:]
        if folder=='detail':
            with zipfile.ZipFile(eye/'extrinsics.npz') as fixed,zipfile.ZipFile(p/'extrinsics.npz') as original_camera:
                assert fixed.read('timestamp_s.npy')==original_camera.read('timestamp_s.npy')
                matrices=fixed.read('T_world_from_camera_usd.npy').split(b'\n',1)[1]
                width=len(matrices)//m['frames']
                assert width in (16*4,16*8) and matrices==matrices[:width]*m['frames']
        assert ev['inputs'][0]==v['inputs'][0] and ev['inputs'][2:]==v['inputs'][2:]
        assert ev['frames']==v['frames'] and ev['max_pts_error_s']<.001 and ev['max_camera_matrix_error']<1e-7
        assert hashlib.sha256((eye/'pair.mp4').read_bytes()).hexdigest()==ev['output_sha256']
        assert hashlib.sha256((eye/'extrinsics.npz').read_bytes()).hexdigest()==ev['inputs'][1]
        payload.append((key+'-'+folder,eye/'pair.mp4'))
    front=joint_root/'review/front'/key if joint_root else None
    has_front=bool(front and (front/'render.json').is_file())
    if has_front and camera_proof:
        geometry=read(front/'framing.json')
        has_front=bool('front' in read(joint_root/'final'/key/'config.json')['views'] and geometry.get('table_source') and geometry['pitch_deg']==0 and geometry['roll_deg']==0 and geometry['table_edge_vertical_difference_px']<1e-5)
    if has_front:
        fv=read(front/'render.json')
        assert fv['inputs'][0]==v['inputs'][0] and fv['inputs'][2:]==v['inputs'][2:]
        assert fv['frames']==v['frames'] and fv['max_pts_error_s']<.001 and fv['max_camera_matrix_error']<1e-7
        assert hashlib.sha256((front/'extrinsics.npz').read_bytes()).hexdigest()==fv['inputs'][1]
        assert hashlib.sha256((front/'pair.mp4').read_bytes()).hexdigest()==fv['output_sha256']
        payload.append((key+'-front',front/'pair.mp4'))
    assert v['frames']==m['frames'] and v['inputs'][0]==m['worker_sha256'] and v['max_pts_error_s']<.001 and v['max_camera_matrix_error']<1e-7
    assert hashlib.sha256((p/'extrinsics.npz').read_bytes()).hexdigest()==v['inputs'][1]
    assert hashlib.sha256(f.read_bytes()).hexdigest()==v['output_sha256']
    meta.append(dict(key=r['key'],name=title(r['key']),cat=categories[r['category']],frames=m['frames'],episode=Path(m['parquet'] or '').stem,official_only=bool(camera_proof),recorded_view='aligned' if extra else 'tasks',K=m['K'],external=alternate,overview=wide,detail=detail,front=has_front,qa=qa,grip=next((part for family,part in grip_parts.items() if key==family or key.startswith(family+"_")),None)))
if joint_root:
    for item in meta:
        cfg=joint_root/'final'/item['key']/'config.json'
        if cfg.exists():
            item['config']=read(cfg)
            for view,record in item['config'].get('views',{}).items():
                if 'microwave_review' in record:
                    record['microwave_review'].update(shown_on_web=True,view_passed=view not in item['qa']['excluded_web_views'])
reason_names['five pad opposition']='五指对捏时长不足'
assert len({m['key'] for m in meta})==len(rows)
meta.sort(key=lambda m:(list(categories.values()).index(m['cat']),m['name'],m['key']))
template=Path(__file__).with_name('viewer.html').read_text()
before,after=template.replace('__INDEX__',json.dumps(meta,ensure_ascii=False).replace('<','\\u003c')).split('<!--MEDIA-->')
tmp=out.with_suffix('.html.tmp')
with tmp.open('wb') as w:
    w.write(before.encode())
    for key,movie in payload:
        w.write(('<script type="application/octet-stream" id="media-'+escape(key)+'">').encode())
        with movie.open('rb') as v:
            while buf:=v.read(3*1024*1024):w.write(base64.b64encode(buf))
        w.write(b'</script>\n')
    w.write(after.encode())
if '--html-only' not in sys.argv:
    calibration()
os.replace(tmp,out)
print(out,len(meta),sum(x['frames'] for x in meta),Counter(m['cat'] for m in meta))
