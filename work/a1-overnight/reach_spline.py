"""Minimum-jerk reach and return between fixed interaction samples on the source timeline."""
from qualification import *
from lock import realize,R
from scipy.sparse.linalg import spsolve
from scipy.sparse import diags,eye
from scipy.ndimage import binary_dilation
from concurrent.futures import ProcessPoolExecutor
import os
V=os.environ.get('A1_SPLINE_VARIANT','overnight_free_reach')
def smooth(P,held,weight):
    n=len(P);D=diags([-np.ones(n-3),3*np.ones(n-3),-3*np.ones(n-3),np.ones(n-3)],[0,1,2,3],shape=(n-3,n),format='csc')
    D2=diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n),format='csc')
    free=~held
    if free.sum()==0:return P.copy()
    A=(eye(n,format='csc')+weight*D.T@D+.18*weight*D2.T@D2).tocsc()
    moved=P.copy();moved[free]=spsolve(A[free][:,free],P[free]-A[free][:,held]@P[held])
    return moved
def solve(k):
    p=plan[k];v=p['variant']
    if p['freeze'] or v in ('outward_push','registered_drawer','knob-brake-184--8.0'):return
    vs=[u for u in [v,'overnight_polish','overnight_material','overnight_contact','overnight_tail','overnight_surface','overnight_affordance'] if (HERE/'checks'/u/(k+'.json')).exists()]
    if V=='overnight_handle_reach':
        vs=[u for u in ('overnight_trim','overnight_pronation','overnight_patch') if (HERE/'scores'/u/(k+'.json')).exists()]
        if not vs:return
    def merit(u):
        q=summarize(k,u)
        return 35*len(q['geometry_reasons'])+.30*q['miss']+.1*q['order_frames']+.18*max(q['world_accel_p99'].values())+.1*max([e['relative_accel_p99'] or 0 for e in q['events']])
    base=min(vs,key=merit);q=summarize(k,base);src=worker_path(k,base)
    if max(q['world_accel_p99'].values())<7 and not q['geometry_reasons']:return
    z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);n=len(x);record={}
    for s in 'LR':
        ww=names.index(s+'_Hand');W=g[:,ww];held=np.zeros(n,bool);held[:2]=True;held[-2:]=True
        for e in specs[k]['windows']:
            if e['side'][0].upper()!=s:continue
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));held[max(0,a-2):min(n,b+2)]=True
        rv=R.from_matrix(W[0,:3,:3].T@W[:,:3,:3]).as_rotvec()
        if np.linalg.norm(np.diff(rv,axis=0),axis=1).max()>np.pi:rv=None
        target=W.copy();target[:,:3,3]=smooth(W[:,:3,3],held,1900)
        if rv is not None:target[:,:3,:3]=W[0,:3,:3]@R.from_rotvec(smooth(rv,held,580)).as_matrix()
        target[held]=W[held]
        realize(x,g,s,target)
        record[s]=dict(fixed=spans(held),max_free_change_mm=round(1000*float(np.linalg.norm(target[:,:3,3]-W[:,:3,3],axis=1).max()),3))
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(key=k,parent=base,parent_sha256=sha(src),solver_sha256=sha(__file__),worker_sha256=sha(d/'worker.npz'),sides=record)))
    evaluate(k,V);assess((V,k));q=summarize(k,V);print(k,q['geometry_reasons'],q['world_accel_p99'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.free-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,[k for k,r in plan.items() if not r['freeze']]))
