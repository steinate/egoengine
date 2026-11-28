"""Retarget an explicitly identified contact interval to the common episode torso and choose the least intrusive branch."""
from qualification import *
from body_path import mesh_model,clearance
from scipy.spatial import ConvexHull
from grade import limits
from parts import audit_part
from support_test import run_one
from carry_probe import build
from lock import fingers,realize,ease,R
from girdle_reach import protract
from render_queue import render

def solve(k):
    bank=read(HERE/'event-bank.json')[k];variant='overnight_event_composite'
    if plan[k]['freeze']:raise ValueError(k)
    base='overnight_tray_robust' if k=='stack_the_boxes_left_right' else 'overnight_compliant_carry'
    if not worker_path(k,base).exists():base=plan[k]['variant']
    src=worker_path(k,base);z=dict(np.load(src));x=z['local'].copy();world=z['world_transform'];fr=np.arange(len(x));win=specs[k]['windows'];geo=Geometry(run,dict(specs[k]['input'],key=k));logs=[]
    def bounds(e):
        return e.get('start',e.get('begin')),e.get('end_exclusive',e.get('end'))
    def covers(outer,inner):
        a,b=bounds(outer);c,d=bounds(inner)
        return (outer['side']==inner['side'] and outer.get('object')==inner.get('object')
                and outer.get('link')==inner.get('link') and a<=c and d<=b)
    for j,e in enumerate(win):
        containing=next((i for i,other in enumerate(win) if i!=j and covers(other,e)
                         and (bounds(other)!=bounds(e) or i<j)),None)
        if containing is not None:
            logs.append(dict(event=j,shared_with=containing,reason='same contact is contained in the longer source interval'))
            continue
        s=e['side'][0].upper();a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));sample=np.unique(np.r_[a,np.linspace(a,b-1,30,dtype=int),b-1]);js=[names.index(s+'_'+d+str(h)) for d in DIGITS for h in (1,2,3)];arm=[names.index(s+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')];wr=arm[-1];sk=skins[s];models=[mesh_model(s,'forearm'),mesh_model(s,'hand')];tb=np.asarray(tables[k]['corners']);eq=ConvexHull(tb[:,:2]).equations;top=np.median(tb[:,2]);G=fk(x,prior['parents'],world);tar=target_for(geo,e,z)
        if k=='stack_the_boxes_left_right' and e['object']=='place_object':
            logs.append(dict(event=j,donor=base,retained_tray=True));continue
        mix=ease((fr-a+22)/22)*ease((b+19-fr)/20)
        for h,other in enumerate(win):
            if h!=j and other['side'][0].upper()==s:
                c=other.get('start',other.get('begin'));d=other.get('end_exclusive',other.get('end'))
                if covers(e,other):continue
                if max(c,a)<min(d,b):raise ValueError('overlapping same-hand contacts require coupled solve')
                mix[c:d]=0
        opts=[]
        for fitted in bank[j]:
            vp=fitted['variant'];p=worker_path(k,vp);assert sha(p)==fitted['worker'];o=dict(np.load(p));y0=o['local'];g0=fk(y0,prior['parents'],o['world_transform']);mask=mix[:,None,None]
            for style in ('joints','world'):
                y=x.copy();idx=js+arm if style=='joints' else js;fingers(y,idx,y0[:,idx,:3,:3],mix)
                if style=='world':
                    W=G[:,wr].copy();goal=g0[:,wr];W[:,:3,3]+=(goal[:,:3,3]-W[:,:3,3])*mix[:,None]
                    W[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(W[:,:3,:3].transpose(0,2,1)@goal[:,:3,:3]).as_rotvec()*mix[:,None]).as_matrix()
                    adj=protract(y,G,s,W,prior['parents'],names,fk,world);realize(y,adj,s,W)
                gg=fk(y,prior['parents'],world);g=gg[sample];body=clearance(models,g,s,8).min();table=deep=0.;miss=cross=0
                for f,gf in zip(sample,g):
                    P=sk.points(gf);sc,M=tar(f);mis=contact(P,sk,sc,M,'grasp');miss+=int(not mis[0]);cross+=bool(crossings(P,sk,gf,s));pp=P*.001;table=max(table,float(np.minimum(-(pp[:,:2]@eq[:,:2].T+eq[:,2]).max(1),top-pp[:,2]).max()*1000));deep=max(deep,-1000*sc.compute_signed_distance(tensor(pp@M[:3,:3].T+M[:3,3]),nthreads=1,nsamples=3).numpy().min())
                ang=np.rad2deg(R.from_matrix((prior['rest'][arm,:3,:3].transpose(0,2,1)@y[sample][:,arm,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(len(sample),4);ex=np.maximum(0,ang-[limits(names[h])[0] for h in arm]).max()
                err=np.linalg.norm(g[:,wr,:3,3]-g0[sample,wr,:3,3],axis=1).max()*1000
                rank=(int(miss>0)+int(cross>0)+int(deep>4)+int(table>3)+int(body<-22)+int(ex>1)+int(fitted['physics']==2),3*miss+4*cross+2.7*max(0,deep-2.6)+3*max(0,table-1)+max(0,-10-body)+2*ex+2*fitted['penalty']+.3*err+7*fitted['physics'])
                opts.append((rank,y,dict(event=j,donor=vp,donor_sha256=sha(p),style=style,sampled_missing=miss,sampled_crossings=cross,max_wrist_deviation_mm=float(err),selection=list(rank))))
        _,x,rec=min(opts,key=lambda c:c[0]);logs.append(rec);print(k,j,rec,flush=True)
    d=folder/variant/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=base,parent_sha256=sha(src),solver_sha256=sha(__file__),worker_sha256=sha(d/'worker.npz'),schedule=logs,input_bank=bank)))
    evaluate(k,variant);assess((variant,k));audit_part((k,variant));run_one((k,variant));build(k,variant);q=summarize(k,variant);print('end',k,q['geometry_reasons'],flush=True)
    if not q['geometry_reasons'] and max(q['world_accel_p99'].values())<=12:render(k,variant)
def safe(k):
    try:solve(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,read(HERE/'event-bank.json')))
