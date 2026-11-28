"""Evaluate every distinct otherwise-promising native motion on the same airborne intervals."""
from qualification import *
from carry_probe import build
from drawer_free import measure
def one(k):
    seen=set()
    for fp in (HERE/'scores').glob('*/'+k+'.json'):
        d=read(fp);v=d['variant'];sig=d['worker']
        if sig in seen:continue
        gr=[s for s in d['geometry_reasons'] if s!='整张布面穿过手指' or k.startswith('fold_')]
        if gr or max(d['world_accel_p99'].values())>13 or max((e['relative_accel_p99'] or 0 for e in d['events']),default=0)>9:continue
        try:
            if k.startswith('push_the_storagefurniture'):
                if plan[k]['variant']=='registered_drawer':continue
                if not any(read(f).get('worker')==sig for f in (HERE/'drawer_free').glob('*/'+k+'.json')):measure(k,v)
            else:
                if not any(read(f).get('worker')==sig for f in (HERE/'airborne').glob('*/'+k+'/*/meta.json')):build(k,v)
            seen.add(sig)
        except Exception:(HERE/(k+'-'+v+'.coverage-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    keys=[k for k in plan if k.startswith(('sort_the_rubbish','recovery_pick_objects','stack_the_boxes','collect_the_shoes','organize_the_brushes','heat_the_food','push_the_storagefurniture','organize_the_alarm_clocks','single_pick','pack_in_objects')) and not plan[k]['freeze']]
    with ProcessPoolExecutor(3) as pool:list(pool.map(one,keys))
