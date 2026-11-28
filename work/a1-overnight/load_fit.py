"""Search native poses and nearby material contacts using the actual friction cone before retargeting."""
from qualification import *
from mesh_parts import extract
from support_test import try_support,run_one
from material_grasp import material
from lock import realize,fingers,ease,R
from parts import audit_part,patch,near_target,contact_intent
from concurrent.futures import ProcessPoolExecutor

V='overnight_load'

def handfit(key):
    base=plan[key]['variant'];row=specs[key];d=folder/V/key
    if plan[key]['freeze'] or not row['windows'] or (d/'config.json').exists():return
    versions=list(dict.fromkeys([base,'overnight_solid','overnight_handle_reach','overnight_exterior','overnight_patch','overnight_contact','overnight_material','overnight_polish','overnight_balance','overnight_joint']))
    bank={}
    for v in versions:
        p=worker_path(key,v)
        if not p.exists():continue
        z=dict(np.load(p));bank[v]=(z['local'],fk(z['local'],prior['parents'],z['world_transform']))
    x=bank[base][0].copy();n=len(x);fr=np.arange(n);notes=[]
    for j,e in enumerate(row['windows']):
        if not e.get('object') or 'vertex' in e or e.get('mode') in ('push','press'):continue
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));s=e['side'][0].upper();sk=skins[s]
        if any(p.get('object')==e['object'] and p['side']==e['side'] and p.get('start',p.get('begin'))<=a and b<=p.get('end_exclusive',p.get('end')) for p in row['windows'][:j]):continue
        tri,T=extract(key,j);P=tri.reshape(-1,3);sc=objtree(P,np.arange(len(P)).reshape(-1,3));mi=P.min(0);ma=P.max(0);com=(mi+ma)/2;size=np.linalg.norm(ma-mi);M=np.linalg.inv(T)
        ss=np.unique(np.linspace(a,b-1,6).astype(int));wr=names.index(s+'_Hand');js=[names.index(s+'_'+digit+str(i)) for digit in DIGITS for i in (1,2,3)]
        intent=contact_intent(key,e['object']);m=patch(key,j) if intent else None
        # The repeated frames are distinct gravitational directions in the asset's own coordinates.
        dirs=[]
        for g in T[ss,2,:3]:
            if not dirs or max(g@u for u in dirs)<.988:dirs.append(unit(g))
        g0=bank[base][1];options=[]
        for v,(xx,gg) in bank.items():
            for f in np.unique(np.linspace(a,b-1,5).astype(int)):
                coords=sk.points(gg[f]);G=gg[f]
                if crossings(coords,sk,G,s):continue
                for axis in np.r_[np.zeros((1,3)),np.eye(3),-np.eye(3)]:
                    for delta in ((0.,) if not axis.any() else (.0016,.0033)):
                        off=axis*delta;inv=M[f].copy();inv[:3,3]+=off
                        p=coords*.001@inv[:3,:3].T+inv[:3,3]
                        sd=sc.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy()
                        if sd.min()<-.0035:continue
                        pads,num,gap=contact(coords,sk,sc,inv,'opposition')
                        if not pads:continue
                        if m is not None and near_target(key,V,j,coords,sc,inv,sk,m) is False:continue
                        ref=inv@G[wr];wrist=T[ss]@ref
                        sh=gg[ss,names.index(s+'_Upperarm'),:3,3];el=gg[ss,names.index(s+'_Forearm'),:3,3]
                        reach=np.linalg.norm(sh-el,axis=1)+np.linalg.norm(el-gg[ss,wr,:3,3],axis=1)
                        over=(np.linalg.norm(wrist[:,:3,3]-sh,axis=1)-reach).max()*1000
                        gravity=[]
                        for up in dirs:
                            lo,hi=try_support(sc,inv,G,[s],com,size,up)
                            gravity.append(80. if lo is None else min(lo,80.))
                        loss=8*max(gravity)+.8*np.mean(gravity)+2*max(0,over)**2+8*max(0,-1000*sd.min()-1.5)**2-.55*min(num,4)+.004*np.max(np.linalg.norm(wrist[:,:3,3]-g0[ss,wr,:3,3],axis=1))*1000
                        options.append((loss,ref,xx[f,js,:3,:3],v,int(f),off.tolist(),gravity))
        if not options:continue
        loss,ref,rot,v,f,off,support=min(options,key=lambda opt:opt[0])
        G=fk(x,prior['parents'],z['world_transform']);W=G[:,wr];D=np.linalg.solve(W,T@ref);D[:a]=D[a];D[b:]=D[b-1]
        blend=ease((fr-a+20)/20)*ease((b+19-fr)/20)
        for p in row['windows']:
            if p==e or p['side'][0].upper()!=s:continue
            c=p.get('start',p.get('begin'));h=p.get('end_exclusive',p.get('end'))
            if h<=a or b<=c:blend[c:h]=0
        goal=W.copy();goal[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(D[:,:3,:3]).as_rotvec()*blend[:,None]).as_matrix()
        goal[:,:3,3]+=(W[:,:3,:3]@(D[:,:3,3]*blend[:,None])[:,:,None])[:,:,0]
        realize(x,G,s,goal);fingers(x,js,rot,blend)
        notes.append(dict(event=j,donor=v,donor_sha256=sha(worker_path(key,v)),frame=f,offset_m=off,gravity_samples=support,score=float(loss),wrist_material=ref.tolist()))
    if not notes:return
    d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x))
    (d/'config.json').write_text(json.dumps(dict(key=key,parent=base,parent_sha256=sha(worker_path(key,base)),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),events=notes)))
    evaluate(key,V);assess((V,key));audit_part((key,V));run_one((key,V));print(key,summarize(key,V)['geometry_reasons'],flush=True)

def safe(k):
    try:handfit(k)
    except Exception:(HERE/(k+'.load-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    keys=['insert_the_markpen_in_penholder_left_arm','insert_the_flower_in_vase_left_arm','hang_the_cup_on_rack_right_arm','hang_the_cup_on_rack_left_arm']
    for k,r in plan.items():
        if not r['freeze'] and r['group']!='关节机构操作' and (HERE/'wrench'/r['variant']/(k+'.json')).exists():
            q=read(HERE/'wrench'/r['variant']/(k+'.json'))
            if any(e.get('tested',0)>=6 and min(e['stable'])<e['tested']*.85 for e in q['events']):keys.append(k)
    with ProcessPoolExecutor(3) as workers:list(workers.map(safe,dict.fromkeys(keys)))
