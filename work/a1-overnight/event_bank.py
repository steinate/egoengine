"""Pick event-specific candidate IK from the measured native contacts, transport and free-load tests."""
from report import *
import math

def spans_count(rows,a,b):
    return sum(max(0,min(b,y+1)-max(a,x)) for x,y in rows)
def recipes():
    selected={}
    for r in load(B/'review.json'):
        k=r['key'];row=plan[k]
        if row['freeze'] or r['status'] not in ['待修','无驱动物理待修'] or row['group']=='关节机构操作' or k.startswith(('fold_','hang_the_cup','insert_the_flower','insert_the_markpen','pick_the_priced_item')):continue
        bank=[]
        for j,ev in enumerate(row['events']):
            e=ev['window'];s=e['side'][0].upper();a=e.get('begin',e.get('start'));b=e.get('end',e.get('end_exclusive'));scores=[]
            stages=list((B/'scores').glob('*/'+k+'.json'));has_air=any((B/'airborne').glob('*/'+k+'/'+str(j)+'/result.json'))
            for p in stages:
                q=load(p);v=q['variant'];checks=B/'checks'/v/(k+'.json');w=B/'wrench'/v/(k+'.json')
                if not checks.exists() or not w.exists() or not q['gate']:continue
                probe=load(checks);events={u['event']:u for u in probe['events']};force={u['event']:u for u in load(w)['events']};ge={u['index']:u for u in q['gate']['events']}
                if j not in events or j not in ge:continue
                h=events[j];f=force.get(j,{});f=f if 'stable' in f else {'tested':0,'stable':[0,0]};g=ge[j];torso=sum(spans_count(q['body'][s+t]['severe'],a,b) for t in ('hand','forearm'));table=spans_count(q['gate']['table'][s],a,b);cross=sum(a<=i<b for i,_ in probe['cross'][s]);missing=spans_count(h['missing'],a,b);seq=spans_count(h['order_reversed'],a,b);unload=f['tested']-f['stable'][0];overlap=spans_count(g['penetration'],a,b)
                penalty=8*(missing+cross+seq+overlap)/max(1,b-a)+.045*max(0,g['peak_mm']-3)+.13*max(0,(h['relative_accel_p99'] or 0)-8)+5*unload/max(1,f['tested'])+.9*(table+torso)/max(1,b-a)
                part=B/'parts'/v/(k+'.json');aff=False
                if part.exists():
                    for f0 in load(part)['events']:
                        if f0.get('event')==j and f0.get('witness_frames') is not None:
                            gap=f0['frames']-f0['witness_frames'];aff=gap>0;penalty+=10*gap/max(1,f0['frames'])
                path=B/'airborne'/v/k/str(j);trial=path/'result.json';physical=0
                if k=='stack_the_boxes_left_right' and e.get('object','')=='place_object' and v!='overnight_tray_robust':continue
                if has_air:
                    physical=1
                    if trial.exists() and load(trial)['worker']==q['worker']:
                        tr=load(trial)['trials']['0.05-0.65'];auth=path/'authored_mass.json'
                        if auth.exists() and load(auth)['worker']==q['worker']:
                            tr=load(auth)['trials'].get('0.65',tr)
                        physical=0 if tr['passed'] and tr.get('peak_normal_per_contact_N',0)<80 else 2
                        penalty+=.12*math.log1p(tr['max_carry_error_mm'])+.005*tr['max_carry_rotation_deg']
                geom=int(missing>0)+int(cross>0)+int(seq>0)+int(overlap>0 or g['peak_mm']>9)+int(aff)+int(unload>.20*f['tested'])
                rank=(2*int(physical==2)+int(physical==1)+min(2,geom),penalty+1.4*physical+.75*geom)
                scores.append((rank,dict(variant=v,worker=q['worker'],physics=physical,geometry=geom,penalty=round(penalty,3))))
            if not scores:break
            bank.append([c[1] for c in sorted(scores,key=lambda item:(item[0],item[1]['variant']))[:4]])
        if len(bank)==len(row['events']) and bank:selected[k]=bank
    (B/'event-bank.json').write_text(json.dumps(selected,indent=2));print('tasks',len(selected));return selected
if __name__=='__main__':recipes()
