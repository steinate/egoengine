"""Interpolate candidate rotations on SO(3), screening world/relative wrist acceleration before expensive mesh replay."""
from qualification import *
from lock import R
from concurrent.futures import ProcessPoolExecutor
from parts import audit_part
V='overnight_balance'
def load(k,v):return dict(np.load(worker_path(k,v)))
def solve(k):
    src=plan[k]['variant']
    if plan[k]['freeze'] or src in ('registered_drawer','outward_push','knob-brake-184--8.0'):return
    opts=[]
    pools=['overnight_solid','overnight_patch','overnight_trim','overnight_handle_reach','overnight_handle_polish','overnight_bounded_body','overnight_tail','overnight_polish','overnight_free_reach','overnight_contact','overnight_material',src]
    vs=[v for v in pools if (HERE/'scores'/v/(k+'.json')).exists()];scores={v:summarize(k,v) for v in vs}
    if len(vs)<2:return
    requested=k.startswith(('hang_the_cup','watering_plants')) or k=='organize_the_colorful_cups'
    def part_penalty(v):
        if not requested:return 0
        audit_part((k,v));pp=HERE/'parts'/v/(k+'.json')
        if not pp.exists():return 800
        return sum(160 if 'error' in e or e.get('witness_frames') is None else (1-e['witness_frames']/e['frames'])*160 for e in read(pp)['events'])
    def rank(v):
        q=scores[v];return 25*len(q['geometry_reasons'])+.075*q['miss']+.04*q['order_frames']+.55*max(0,max(q['world_accel_p99'].values())-12)+.7*max(0,max(e['relative_accel_p99'] or 0 for e in q['events'])-8)+part_penalty(v)
    priority=sorted(vs,key=rank);base=priority[0]
    if not scores[base]['geometry_reasons'] and max(scores[base]['world_accel_p99'].values())<=12 and max(e['relative_accel_p99'] or 0 for e in scores[base]['events'])<=8 and not part_penalty(base):return
    best=load(k,base);xx=best['local'];g=fk(xx,prior['parents'],best['world_transform']);geo=Geometry(run,dict(specs[k]['input'],key=k));targets={};fr=np.arange(len(xx))
    for j,e in enumerate(specs[k]['windows']):
        if 'vertex' in e:continue
        target=target_for(geo,e,best);a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));Ms=[]
        for f in range(a,b):Ms.append(target(f)[1])
        targets[j]=(np.stack(Ms),target,a,b,names.index(e['side'][0].upper()+'_Hand'),e)
    for alt in priority[1:6]:
        z=load(k,alt);Y=z['local']
        rot0=xx[:,:,:3,:3];dr=R.from_matrix((rot0.transpose(0,1,3,2)@Y[:,:,:3,:3]).reshape(-1,3,3)).as_rotvec().reshape(len(xx),-1,3)
        if np.abs(dr).max()<.001:continue
        for alpha in (.06,.13,.22,.32,.45,.58,.72,.87,.94):
            xp=xx.copy();xp[:,:,:3,:3]=rot0@R.from_rotvec((alpha*dr).reshape(-1,3)).as_matrix().reshape(rot0.shape)
            G=fk(xp,prior['parents'],best['world_transform']);bad=0;good=0;depth=0;cross=0;acc_w=0.;acc_o=0.
            for s in 'LR':
                w=names.index(s+'_Hand');acc_w=max(acc_w,np.quantile(np.linalg.norm(np.diff(G[:,w,:3,3],n=2,axis=0)*1000,axis=1),.99))
            for j,(M,t,a,b,w,e) in targets.items():
                xyz=(M@G[a:b,w])[:,:3,3];acc_o=max(acc_o,float(np.quantile(np.linalg.norm(np.diff(xyz,n=2,axis=0)*1000,axis=1),.99)) if b-a>2 else 0.)
                s=e['side'][0].upper();sk=skins[s];mode=response(k,e)
                for f in np.unique(np.linspace(a,b-1,min(11,b-a)).astype(int)):
                    pts=sk.points(G[f]);sc,inv=t(f);p=pts*.001@inv[:3,:3].T+inv[:3,3]
                    ct,pa,gap=contact(pts,sk,sc,inv,mode);bad+=int(not (pa if mode=='push' else ct));good+=min(pa,4)
                    depth=max(depth,-1000*float(sc.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy().min()))
                    cross+=int(bool(crossings(pts,sk,G[f],s)))
            score=45*bad+80*cross+5*max(0,depth-2.7)**2+3*max(0,acc_w-11.1)**2+3*max(0,acc_o-7.5)**2+.07*acc_w+.11*acc_o+.01*rank(alt)-.04*good
            opts.append((score,alt,alpha))
    if not opts:return
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True)
    score,alt,alpha=min(opts);delta=R.from_matrix((xx[:,:,:3,:3].transpose(0,1,3,2)@load(k,alt)['local'][:,:,:3,:3]).reshape(-1,3,3)).as_rotvec();rot=R.from_rotvec(alpha*delta).as_matrix().reshape(xx[:,:,:3,:3].shape)
    xp=xx.copy();xp[:,:,:3,:3]=xp[:,:,:3,:3]@rot
    np.savez_compressed(d/'worker.npz',**dict(best,local=xp));(d/'config.json').write_text(json.dumps(dict(parent=base,alternate=alt,parent_sha256=sha(worker_path(k,base)),alternate_sha256=sha(worker_path(k,alt)),blend=alpha,score=score,solver_sha256=sha(__file__),worker_sha256=sha(d/'worker.npz'))))
    evaluate(k,V);assess((V,k));audit_part((k,V));q=summarize(k,V);print(k,base,alt,alpha,q['geometry_reasons'],q['world_accel_p99'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.balance-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    keys=[k for k in plan if not plan[k]['freeze']];keys.sort(key=lambda k:not k.startswith(('hang_the_cup','watering_plants','stack_the_boxes')))
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,keys))
