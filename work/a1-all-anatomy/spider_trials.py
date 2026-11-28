"""Use official SPIDER samples to score changes of native fingers against an undriven object."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from free_load import *
from sequence_contact import loss,gate,paired,motion,peakrot
import subprocess,functools
@functools.lru_cache(maxsize=4)
def material(k,j):
    p=dest/k;r=read(p/'task.json');fields=sources(r);q=read(p/'free-load.json');e=next(e for e in q['events'] if e['event']==j);l,h=e['start'],e['end'];field=fields[j];T=field.T[l:h]
    for f in old_archive.glob('airborne/*/'+k+'/'+str(j)+'/probe.npz'):
        m=read(f.with_name('meta.json'));arc=np.load(f)
        if m['frames']==[l,h] and m['cad_sha']==e['asset_sha'] and np.allclose(T,arc['T'],atol=.0002):break
    model={key:arc[key] for key in arc if key.startswith('obj_')};model.update(T=T,b=np.array(0),e=np.array(h-l),mass=np.array(e['mass_kg']),initial_object_twist=np.r_[(T[1,:3,3]-T[0,:3,3])*30,R.from_matrix(T[0,:3,:3].T@T[1,:3,:3]).as_rotvec()*30])
    z=dict(np.load(p/'worker.npz'));return r,z,e,m,model,fields
def pose(k,j,param):
    row,z,e,meta,base,fields=material(k,j);s=row['events'][j]['side'][0].upper();a,b=row['events'][j]['start'],row['events'][j]['end_exclusive'];x=z['local'].copy();n=len(x);f=np.arange(n);u=np.clip(np.array(param),-2.3,2.3);w=ease((f-a+18)/18)*ease((b+17-f)/18);W=z['world_transform'];ids=finger_bones(s);sign=1 if s=='R' else -1
    root=int(np.flatnonzero(parents<0)[0]);T=fields[j].T;shift=T[np.clip(f,a,b-1),:3,:3]@(u[:3]*.0025)
    x[:,root,:3,3]+=shift@W[:3,:3]*w[:,None]
    flex=angles(x,rest,names,s);bend=w[:,None,None]*np.array([u[3]+u[4],u[3]+u[5],u[3],u[3]])[None,:,None]*np.array([2.5,5.,3.4])
    d=np.clip(flex+bend,0,np.stack((angular['MCP_max'],[85]*4,[65]*4),1))-flex
    x[:,ids[1:],:3,:3]=x[:,ids[1:],:3,:3]@mats(np.deg2rad(d[...,None])*np.array([0,0,sign]))
    delta=np.zeros((n,3,3));delta[:,:,2]=w[:,None]*np.deg2rad(u[6]*np.array([3.5,4.,2.6])*sign);delta[:,0,0]=w*np.deg2rad(4*u[7])
    cur=tr(rest[ids[0],:3,:3])@x[:,ids[0],:3,:3]@mats(delta);x[:,ids[0],:3,:3]=rest[ids[0],:3,:3]@mats(clipped(matrot(cur),np.deg2rad([68,55,65])[None,:,None]))
    return x
def trial(item):
    k,j,u=item;r,z,e,m,model,fs=material(k,j);l,h=e['start'],e['end'];x=pose(k,j,u);G=fk(x[l:h],parents,z['world_transform']);model=dict(model)
    for s in m['sides']:
        sk=skins[s];pts=whole_skin(G,sk);dom=sk.bones[sk.coeff[:,:,3].argmax(1)]
        if hits_all(G,sk).any():return -1000.,None
        for suff in ['Hand',*[d+str(b) for d in DIGITS for b in (1,2,3)]]:
            nm=s+'_'+suff;v=pts[:,dom==names.index(nm)];pos=v.mean(1);dv=v-pos[:,None];ref=dv[len(dv)//2];U,_,Vt=np.linalg.svd(ref.T@dv);U[:,:,-1]*=np.linalg.det(U@Vt)[:,None]
            model['after_g_'+nm]=ref[ConvexHull(ref).vertices];model['after_rot_'+nm]=tr(U@Vt);model['after_pos_'+nm]=pos
    res=physics.simulate(model,mu=.65,stage='hold');score=-(max(0,res['max_carry_error_mm']-23)*.6+max(0,res['max_carry_rotation_deg']-18)+70*(1-res['contact_fraction'])+.05*np.linalg.norm(u))
    return float(score),res
def choose(k,j,samples):
    row,z,e,m,model,fs=material(k,j);p=dest/k;c=read(p/'analysis.json');src=np.load(p/'source.npz');old=fk(src['local'],parents,src['world_transform'])
    for score,param,res in sorted(samples,key=lambda t:-t[0]):
        if not res or not res['passed']:continue
        x=pose(k,j,param);G=fk(x,parents,z['world_transform']);mm=motion(G,x);after={}
        for s in 'LR':
            q,bad=limits(x,G,s);rates={names[t]:round(peakrot(x[:,t,:3,:3]),3) for t in [*jids(s),*finger_bones(s).ravel()]}
            if bad.any() or q['肘横移']['max']>8 or max(rates.values())>6 or rates[s+'_Hand']>4 or mm[s]['wrist_speed_peak_mm_frame']>42 or mm[s]['wrist_accel_peak_mm_frame2']>14 or hits_all(G,skins[s]).any():break
            after[s]=dict(joints=q,bad=0,cross=0,peak_steps=rates,**mm[s])
        else:
            if paired(G).any():continue
            ee=contacts(row,G,old,fs);old_ev=c['contacts']
            if any(gate([a]) and not gate([b]) for a,b in zip(old_ev,ee)) or loss(ee)>loss(old_ev)+2:continue
            o=dest/'spider-candidates'/k;o.mkdir(parents=True,exist_ok=True);np.savez_compressed(o/'worker.npz',**dict(z,local=x));sha=hashlib.sha256((o/'worker.npz').read_bytes()).hexdigest();(o/'analysis.json').write_text(json.dumps(dict(c,worker_sha256=sha,after=after,contacts=ee,official_spider=dict(commit='1d607af226dcb5aeb8c1013335732ab513fff125',event=j,params=param,passive=res)),ensure_ascii=False));(o/'bilateral.json').write_text(json.dumps(dict(worker_sha256=sha,frames=[])));return True
    return False
if __name__=='__main__':
    from prepare import remote
    for k,j in [('sort_the_rubbish_1l2r',0),('arrange_the_tableware',1),('hang_the_cup_on_rack_left_arm',0),('insert_the_flower_in_vase_right_arm',0)]:
        proc=subprocess.Popen(['ssh','-o','ControlPath=/tmp/a1-full-%C','-o','ConnectTimeout=10','aliyun','cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" '+str(1282+j)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True);seen=[]
        with ProcessPoolExecutor(5) as pool:
            for line in proc.stdout:
                if line.startswith('SAMPLES '):
                    params=json.loads(line[8:]);results=list(pool.map(trial,[(k,j,u) for u in params]));seen.extend((score,u,res) for u,(score,res) in zip(params,results));proc.stdin.write(json.dumps([s for s,_ in results])+'\n');proc.stdin.flush()
                elif line.startswith('RESULT '):
                    u=json.loads(line[7:]);score,res=trial((k,j,u));seen.append((score,u,res))
        rc=proc.wait();o=dest/'rollout-report';o.mkdir(exist_ok=True);(o/(k+'.json')).write_text(json.dumps(dict(key=k,event=j,solver_exit=rc,samples=seen,worker_sha256=read(dest/k/'analysis.json')['worker_sha256'])))
        print(k,rc,len(seen),sum(bool(res and res['passed']) for s,u,res in seen),choose(k,j,seen),flush=True)
