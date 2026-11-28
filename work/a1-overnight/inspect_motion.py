"""Measure bilateral contact, anatomical finger order and relative motion in the actual clip."""
from pathlib import Path
import sys
import json
import traceback
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'a1-all-grasps'))
from gate import *
from audit import DIGITS
from frame_visibility import examine
plan=read(HERE/'manifest.json')
def evaluate(k,v):
    recipe=plan[k]
    dest=HERE/'checks'/v/(k+'.json')
    row=specs[k].copy()
    if v=='registered_drawer':
        info=read(run/'a1-drawer-register/config.json')
        row['input']=dict(info['views']['tasks']['input']) if 'input' in info['views']['tasks'] else info['views']['tasks']
        pose=run/'a1-drawer-register/worker.npz'
    else:pose=Path(row['input']['worker']) if v=='before' else folder/('candidate' if v=='after' else v)/k/'worker.npz'
    digest=sha(pose)
    if dest.exists() and read(dest)['worker']==digest:return read(dest)
    if v==recipe['variant']:assert digest==recipe['worker'],k
    z=dict(np.load(pose));g=fk(z['local'],prior['parents'],z['world_transform'])
    geo=Geometry(run,dict(row['input'],key=k));parts=[];timing={}
    for j,e in enumerate(row['windows']):
        s=e['side'][0].upper();sk=skins[s];joints=[names.index(s+'_'+d+'1') for d in DIGITS[1:]]
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
        mode=response(k,e,v);target=target_for(geo,e,z);basis=unit(g[:,joints[-1],:3,3]-g[:,joints[0],:3,3])
        close=[];support=[];contacts=[];positions=[];frames=[];twist=[]
        for f in range(a,b):
            tree,M=target(f);p=sk.points(g[f]);tc=np.stack([p[ix].mean(0) for ix in sk.tip])
            adjacent=np.diff(tc[1:],axis=0)@basis[f]
            # A reversal is a screening flag. Thumb opposition and thin cloth pinches
            # use different contact normals and must not be tested as a full cylindrical wrap.
            close.append(adjacent.min());frames.append(f)
            n,pa,gap=contact(p,sk,tree,M,mode);support.append(bool(pa if mode=='push' else n));contacts.append(pa)
            wrist=g[f,names.index(s+'_Hand')];positions.append((M@wrist)[:3,3]*1000);twist.append(wrist[:3,3]*1000)
        def accel(values):
            ar=np.diff(np.array(values),n=2,axis=0)
            return round(float(np.quantile(np.linalg.norm(ar,axis=1),.99)),2) if len(ar) else None
        runs0=lambda mask:[[a+l,a+r] for l,r in spans(mask)]
        parts.append(dict(event=j,side=s,grip=recipe['events'][j]['grip'],frames=b-a,order_reversed=runs0(np.array(close)<-1.5),min_order_mm=round(float(min(close)),2),missing=runs0(~np.array(support)),pad_count_median=float(np.median(contacts)),relative_accel_p99=accel(positions),world_accel_p99=accel(twist)))
    result=dict(worker=digest,variant=v,events=parts)
    if v!='registered_drawer':
        review(k,v);qualify(k,v)
        audit=read(folder/v/(k+'.json'));gate=read(folder/'gates'/v/(k+'.json'));assert audit['sha256']==gate['sha']==digest
        result.update(cross=audit['cross'],gate=gate)
    dest.parent.mkdir(exist_ok=True,parents=True);tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False));tmp.replace(dest);return result
def run_one(k):
    try:
        evaluate(k,plan[k]['variant']);print('audited',k,flush=True)
    except Exception:
        (HERE/(k+'.error')).write_text(traceback.format_exc());print('error',k,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:list(pool.map(run_one,[k for k,r in plan.items() if not r['freeze']]))
