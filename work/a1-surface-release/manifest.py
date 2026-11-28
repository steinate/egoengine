"""Build the release ledger against the previous publication, keeping unapproved candidates separate."""
import html,json
from pathlib import Path
from review import prior,rows,store,read,here

def ledger(cases,notes):
    framing=read(store/'source/a1-contact-refit-v11/object-framing.json')
    result={}
    for k,r in cases.items():
        accepted=notes.get(k)
        hold=read(here/'holds.json').get(k) if not accepted else None
        if accepted:best=next(z for z in r['candidates'] if z['version']==accepted['version'])
        elif hold:best=next(z for z in r['candidates'] if z['version']==hold['version'])
        else:
            def cost(z):
                a=z['after']
                geom=sum(a[j] for j in ['穿目标表面','穿桌面','穿机身','物体先动','运动中脱离'])
                return (geom>0,a['穿目标表面'],geom,len(z['rejections']), 'status' not in z,a['双指支撑不足'],a['躯干包络'],a['指垫出画'])
            best=min(r['candidates'],key=cost)
        labels=list(best['rejections'])
        labels.extend(i['tag'] for i in best.get('issues',[]))
        labels.extend(best.get('rgb_rejections',[]))
        if rows[k]['recorded_view']=='aligned':labels.append('官方记录为外部机位')
        if not accepted:
            labels.extend(q for q,v in best['after'].items() if v)
            if hold:labels.insert(0,hold['reason'])
            if not labels:labels.append('尚缺双视角整条通过的证据')
        reason=list(dict.fromkeys(labels))
        pretty={'arm_velocity':'手臂角速度','arm_acceleration':'手臂角加速度','arm_jerk':'手臂角加加速度','digits_velocity':'手指角速度','digits_jerk':'手指角加加速度','外部机位':'官方记录为外部机位'}
        reason=list(dict.fromkeys(pretty.get(label,label) for label in reason))
        result[k]=dict(task=r['name'],published=bool(accepted),candidate_version=best['version'],previous=r['previous_version'],previous_target_frames=r['before']['穿目标表面'],candidate_target_frames=best['after']['穿目标表面'],candidate_metrics=best['after'],remaining=reason,manual_hold=hold,official_view=rows[k]['recorded_view'],target_projection=framing.get(k),previous_spans=[i['ranges'] for i in prior[k]['issues'] if i['tag']=='穿目标物'],candidate_visual_status=best.get('status'),candidate_sha256=best.get('video_sha256'),review_notes=accepted['note'] if accepted else None)
    return result
def section(result):
    passed=sum(v['published'] for v in result.values());items=[]
    for k,r in result.items():
        status='已更新' if r['published'] else '保留上一版'
        why=r['review_notes'] if r['published'] else '、'.join(r['remaining'])
        if not r['published'] and isinstance(r['target_projection'],list):
            missing=sum(hi-lo+1 for e in r['target_projection'] for lo,hi in e['entire_mesh_outside_bounds'])
            if missing:why+=f'。在官方机位有 {missing} 个交互事件帧，目标网格整体在画外'
        items.append('<li><a href="InternData-A1-三视角同步审阅.html#'+html.escape(k)+'">'+html.escape(r['task'])+'</a> · '+status+' · 穿目标物事件帧 '+str(r['previous_target_frames'])+' → '+str(r['candidate_target_frames'])+'。'+html.escape(why)+'</li>')
    return '<details class="method"><summary>31 项手穿目标物专项 · '+str(passed)+' 项更新</summary><p>左值来自上次发布，右值为本次候选。未通过项可点开查看上次发布的视频。</p><ol>'+''.join(items)+'</ol></details>'
