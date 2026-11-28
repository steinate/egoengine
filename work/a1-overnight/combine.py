"""Search compatible arm branches per phase; assess every interpolated pose on the original episode."""
from qualification import *
from lock import realize
from audit import DIGITS
from patchaudit import assess
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
V=os.environ.get('A1_COMBINE_VARIANT','overnight_contact')
ledger=read(HERE/'ledger.json')
def solve(k):
    meta=plan[k]
    if meta['freeze'] or meta['variant'] in ('registered_drawer','outward_push','knob-brake-184--8.0'):return
    out=folder/V/k;out.mkdir(exist_ok=True,parents=True)
    primary=meta['variant'];base=ledger[k]['best_geometry_variant'] if primary=='before' else primary
    vs=[]
    additional=['overnight_solid','overnight_patch','overnight_handle_polish','overnight_trim','overnight_free_reach','overnight_handle_reach','overnight_contact','overnight_bounded_body','overnight_arm_branch','overnight_tail','overnight_polish','overnight_affordance'] if V!='overnight_contact' else []
    if V=='overnight_supported':
        additional=['overnight_load','overnight_cavity','overnight_exterior','overnight_joint','overnight_balance','overnight_finger_track',*additional]
    for v in dict.fromkeys([base,primary,*additional,'overnight_material','overnight_surface','locked','refined','polished','finalfit','trajectory','clavicle','sequence','bridge','affineshoulder','cloth_edge','reach','templates']):
        if (folder/'gates'/v/(k+'.json')).exists() and worker_path(k,v).exists():vs.append(v)
    zz=dict(np.load(worker_path(k,base)));baseX=zz['local'];n=len(baseX);x=baseX.copy();row=specs[k];gs=[];xs=[];aus=[];gates=[];rec={}
    # Cache complete blocks; both hands share the same time array and articulated scene.
    for v in vs:
        xx=np.load(worker_path(k,v))['local'];xs.append(xx);gs.append(fk(xx,prior['parents'],zz['world_transform']));aus.append(read(folder/v/(k+'.json')));gates.append(read(folder/'gates'/v/(k+'.json')))
    for s in 'LR':
        parts=[names.index(s+'_'+j) for j in ['Clavicle','Upperarm','Forearm','Hand']]+[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        sk=skins[s];w=parts[3];count=len(vs);E=np.zeros((n,count));positions=[];rotations=[];directions=[]
        for i,v in enumerate(vs):
            q=E[:,i];q+=.002*i
            au,ga=aus[i],gates[i]
            for f,cross in au['cross'][s]:q[f]+=1000+len(cross)*150
            for a,b in ga['table'].get(s,[]):q[a:b+1]+=550
            g=gs[i];W=g[:,w];positions.append(W[:,:3,3]);rotations.append(W[:,:3,:3]);basej=np.array([parts[j] for j in (7,10,13,16)])
            native=unit(g[:,basej[-1],:3,3]-g[:,basej[0],:3,3])
            # A direction vector per digit makes a silent sign flip expensive even if its midpoint barely moves.
            tips=np.stack([g[:,j+2,:3,3] for j in basej],1);directions.append(tips)
            acc=np.linalg.norm(np.diff(W[:,:3,3],n=2,axis=0),axis=1)*1000;q[1:-1]+=.10*acc+.28*np.maximum(0,acc-5)**1.3
            for e in au['events']:
                if e['side']!=s:continue
                a,b=e['start'],e['end'];geo=ga['events'][e['index']];bad=e.get('missing_patch' if e['action']=='push' else 'missing_opposition',[])
                q[bad]+=430
                for il,ir in geo['penetration']:q[il:ir+1]+=600
                if geo['early_motion'] is not None:q[geo['early_motion']]+=490
                for f in range(a,b):
                    pp=sk.points(g[f]);idx=[pp[t].mean(0) for t in sk.tip[1:]];gap=(np.diff(idx,axis=0)@native[f]).min()
                    q[f]+=45*max(0,2-gap)**1.2
            if V!='overnight_contact':
                if V=='overnight_supported':
                    cabin=HERE/'appliance'/v/(k+'.json')
                    if cabin.is_file():
                        case=read(cabin)['sides'][s]
                        for l,r in case['hand_shell']+case['forearm_shell']:q[l:r+1]+=1100
                    wr=HERE/'wrench'/v/(k+'.json')
                    if wr.is_file():
                        for event in read(wr)['events']:
                            if 'error' in event or not event['tested']:continue
                            e=row['windows'][event['event']]
                            if e['side'][0].upper()!=s:continue
                            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
                            fs=event['frame_indices'];penalty=[min(300,max(0,(t[0] if t[0] is not None else 38)-7)*9) for t in event['load_multiples']]
                            q[fs[0]:fs[-1]+1]+=np.interp(np.arange(fs[0],fs[-1]+1),fs,penalty)
                    elif meta['group']!='关节机构操作':
                        for e in row['windows']:
                            if e['side'][0].upper()==s and e.get('object'):
                                q[e.get('start',e.get('begin')):e.get('end_exclusive',e.get('end'))]+=75
                pp=HERE/'parts'/v/(k+'.json')
                if pp.exists():
                    for semantic in read(pp)['events']:
                        idx=semantic['event'];ev=row['windows'][idx]
                        if ev['side'][0].upper()!=s:continue
                        start=ev.get('start',ev.get('begin'));end=ev.get('end_exclusive',ev.get('end'))
                        if 'error' in semantic:q[start:end]+=140
                        elif semantic.get('witness_frames') is not None:q[start:end]+=650*(1-semantic['witness_frames']/semantic['frames'])
                scorepath=HERE/'scores'/v/(k+'.json')
                if scorepath.is_file():
                    sq=read(scorepath)
                    for item in sq['events']:
                        if item['side']==s:
                            for l,r in item['order_reversed']:q[l:r+1]+=960
                from grade import limits
                rest=prior['rest'][parts,:3,:3]
                rots=rest.transpose(0,2,1)@xs[i][:,parts,:3,:3]
                upper=np.rad2deg(np.arccos(np.clip((np.trace(rots,axis1=-2,axis2=-1)-1)*.5,-1,1)))
                bounds=np.array([limits(names[j])[0] for j in parts])
                q+=60*np.maximum(0,upper-bounds-.1).max(1)**1.3
            if (HERE/'scores'/v/(k+'.json')).exists():
                ss=read(HERE/'scores'/v/(k+'.json'))
                for tag in (s+'hand',s+'forearm'):
                    for l,r in ss['body'][tag]['severe']:q[l:r+1]+=800
        p=np.stack(positions,1);t=np.stack(directions,1);Q=np.stack(rotations,1)
        prob=E[0].copy();back=[]
        for f in range(1,n):
            dp=np.linalg.norm(p[f-1,:,None]-p[f,None],axis=-1)*1000
            dg=np.max(np.linalg.norm(t[f-1,:,None]-t[f,None],axis=-1),axis=-1)*1000
            rot=np.einsum('aij,bij->ab',Q[f-1],Q[f]);angle=np.rad2deg(np.arccos(np.clip((rot-1)*.5,-1,1)))
            trans=(45+1.7*dp+2.3*dg+1.3*angle)*(1-np.eye(count))
            loss=prob[:,None]+trans;P=loss.argmin(0);prob=loss[P,np.arange(count)]+E[f];back.append(P)
        path=[int(prob.argmin())]
        for prev in reversed(back):path.append(int(prev[path[-1]]))
        path=np.asarray(path[::-1]);weights=gaussian_filter1d(np.eye(count)[path],2.2,axis=0,mode='nearest')
        matrices=np.stack([xx[:,parts,:3,:3] for xx in xs]);ref=matrices[path,np.arange(n)];rv=np.zeros((n,len(parts),3))
        for i,m in enumerate(matrices):rv+=R.from_matrix((ref.transpose(0,1,3,2)@m).reshape(-1,3,3)).as_rotvec().reshape(n,len(parts),3)*weights[:,i,None,None]
        x[:,parts,:3,:3]=ref@R.from_rotvec(rv.reshape(-1,3)).as_matrix().reshape(ref.shape)
        if V=='overnight_supported':
            # Donor stances may vary. Bring the chosen wrist back to the same
            # world-space contact after transplanting that arm's joint rotations.
            g=fk(x,prior['parents'],zz['world_transform']);W=g[:,w].copy()
            G0=Q[np.arange(n),path]
            turns=sum(R.from_matrix(G0.transpose(0,2,1)@Q[:,i]).as_rotvec()*weights[:,i,None] for i in range(count))
            W[:,:3,:3]=G0@R.from_rotvec(turns).as_matrix();W[:,:3,3]=np.einsum('fi,fij->fj',weights,p)
            realize(x,g,s,W)
        rec[s]=[dict(donor=v,frames=spans(path==i)) for i,v in enumerate(vs) if (path==i).any()]
    np.savez_compressed(out/'worker.npz',**dict(zz,local=x))
    (out/'config.json').write_text(json.dumps(dict(key=k,worker_sha256=sha(out/'worker.npz'),parent=base,donor_digests={v:sha(worker_path(k,v)) for v in vs},branches=rec,event_policy=meta['events'],solver_sha256=sha(__file__)),ensure_ascii=False))
    evaluate(k,V);assess((V,k));print(k,check(k,V),flush=True)
    if V=='overnight_supported':
        from parts import audit_part
        from support_test import run_one
        audit_part((k,V));run_one((k,V));summarize(k,V)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.combine-error')).write_text(traceback.format_exc());print('error',k,flush=True)
if __name__=='__main__':
    keys=[k for k,r in plan.items() if not r['freeze']];keys.sort(key=lambda k:not bool(ledger[k]['unresolved']))
    with ProcessPoolExecutor(5) as pool:list(pool.map(safe,keys))
