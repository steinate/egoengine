"""Check every displayed appliance pose and every plausible replacement against all fixed visual triangles."""
from appliance_witness import *
from concurrent.futures import ProcessPoolExecutor
def run(k):
    displayed=read(HERE/'website-displayed.json') if (HERE/'website-displayed.json').is_file() else {}
    variants=[plan[k]['variant'],displayed.get(k,{}).get('variant',plan[k]['variant'])]
    for r in (HERE/'scores').glob('overnight*/'+k+'.json'):
        q=read(r)
        if not q['geometry_reasons']:variants.append(q['variant'])
    done=set()
    for v in dict.fromkeys(variants):
        p=worker_path(k,v)
        if not p.exists():continue
        sig=sha(p);out=HERE/'appliance_witness'/v/(k+'.json')
        if sig in done or out.is_file() and read(out)['worker']==sig:continue
        done.add(sig)
        try:check(k,v)
        except Exception:(HERE/(k+'-'+v+'.witness-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:list(pool.map(run,[k for k in plan if 'microwave' in k and not plan[k]['freeze']]))
