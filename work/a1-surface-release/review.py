"""Compare each new candidate against the source actually present on the review site."""
import json,sys,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'a1-contact-refit'))
from media import cache,rows,read,sha,frames
from PIL import Image,ImageDraw
spec=importlib.util.spec_from_file_location('audit',here.parent/'a1-grasp-audit/report.py');qa=importlib.util.module_from_spec(spec);spec.loader.exec_module(qa)
store=cache/'surface-release';old=read(store/'prior-InternData-A1-90项三视角质检.json')
prior={r['key']:r for r in old['tasks']};sel=read(store/'prior-selected.json');targets=read(here/'keys.json')
def verify_early_door(report,version):
    # The annotated start and the encoder-derived start can differ. Preserve both and
    # only resolve the attribution if the full native replay independently witnesses contact.
    if report['key']!='open_the_microwave_right_arm_part1' or not report['issues']:
        return report
    p=store/'source'/version/'door-proof.json'
    if not p.exists():return report
    proof=read(p);start=proof['start'];angle=proof['door_rotation_deg']
    if not (proof['worker_sha256']==report['worker_sha256'] and len(angle)==report['frames']
            and proof['observed_contact_lead_frames']>=7 and proof['two_finger_gap_peak_prestart_mm']<3
            and start==next((i for i,v in enumerate(angle) if v>.2),None)
            and not proof['target_crossing'] and not proof['housing_crossing']):return report
    relevant=[i for i in report['issues'] if i['tag']=='起动归因' and '动作起点与标注不一致' in i['reason']]
    if relevant:
        report['resolved_issues']=relevant
        report['independent_onset']=proof
        report['issues']=[i for i in report['issues'] if i not in relevant]
        report['status']='不通过' if any(i['status']=='不通过' for i in report['issues']) else ('待复核' if report['issues'] else '通过')
    return report
def verify_current_pixels(report, version):
    # Older human observations are attached to the old movie. An updated observation
    # must name the exact encoded clip and the specific legacy finding it supersedes.
    p=store/'current-visual-evidence.json'
    evidence=read(p).get(report['key']) if p.exists() else None
    if not evidence or evidence['version']!=version or evidence['video_sha256']!=report['video_sha256'] or evidence['worker_sha256']!=report['worker_sha256']:
        return report
    assert {'front', 'tasks'}==set(evidence['native_views'])
    assert len(set(evidence['frames']))>=4 and all(0<=f<report['frames'] for f in evidence['frames'])
    resolved=[i for i in report['issues'] if i['tag']==evidence['tag'] and i['reason']==evidence['previous_observation']]
    if resolved:
        report.setdefault('resolved_issues',[]).extend(resolved)
        report['issues']=[i for i in report['issues'] if i not in resolved]
        report['visual_reinspection']=evidence
        report['status']='不通过' if any(i['status']=='不通过' for i in report['issues']) else ('待复核' if report['issues'] else '通过')
    return report

def collect():
    result={};pending=[]
    for k,base in targets.items():
        candidates=[];row=rows[k]
        for d in cache.glob('a1-contact-refit-v*'):
            if int(d.name.rsplit('v',1)[1])<11:continue
            sf=d/'scores'/(k+'.json')
            if not sf.exists():continue
            s=read(sf);entry={'version':d.name,'after':s['after'],'rejections':s['rejections'],'smoothness':s['smoothness'][1]};candidates.append(entry)
            folder=d/'review'/k
            if not (folder/'checked.json').exists():continue
            ck=read(folder/'checked.json');entry['rgb_rejections']=ck['rejections'];qa.root=d
            cfg=read(folder/'config.json');f=prior[k]['frame']
            a=qa.build(dict(row,config=cfg),prior[k]['id'],str(f)+' 本轮使用官方记录机位及固定正面核对。',{k:{'sha256':ck['hash']}},folder/'triplet.mp4')
            a=verify_current_pixels(verify_early_door(a,d.name),d.name)
            entry.update(status=a['status'],issues=a['issues'],video_sha256=ck['hash'])
            if a['status']=='通过' and not s['rejections'] and not ck['rejections']:
                pending.append((k,d,ck['hash']))
        result[k]={'name':prior[k]['name'],'previous_version':base,'before':next(m for m in read(store/'prior-metrics.json') if m['key']==k)['after'],'candidates':candidates}
    (store/'checked.json').write_text(json.dumps(result,ensure_ascii=False,indent=1))
    return pending
def sheets(pending):
    out=store/'eyes';out.mkdir(exist_ok=True)
    for k,d,h in pending:
        file=out/(k+'-'+d.name+'.jpg')
        if file.is_file():continue
        ev=read(d/'result'/(k+'.json'))['events']
        fs=set([prior[k]['frame'],rows[k]['frames']-1])
        for e in ev:fs.update([e['b'],(3*e['b']+e['end'])//4,(e['b']+e['end'])//2,e['end']-1])
        for issue in prior[k]['issues']:
            if issue['tag'] in ('穿目标物','穿机构外壳'):fs.update((a+b)//2 for a,b in issue['ranges'][:3])
        if k=='heat_the_food_in_the_microwave':fs.update([116,144,185,213,240,260,265,488,510])
        fs=sorted(fs);path=d/'review'/k/'triplet.mp4';images=frames(path,fs,960);w=800
        canvas=Image.new('RGB',(w*2,(len(fs)+1)//2*164),'#f8f7f0');draw=ImageDraw.Draw(canvas)
        for i,(f,im) in enumerate(zip(fs,images)):
            x=(i%2)*w;y=i//2*164;draw.text((x+3,y+2),f'{k} F{f}',fill='black');canvas.paste(Image.fromarray(im).resize((w,146)),(x,y+16))
        canvas.save(file,quality=87)
if __name__=='__main__':
    pending=collect();sheets(pending);print('Full-pass candidates',[(k,d.name) for k,d,h in pending])
