"""Refine loaded grip sites with full-hold SPIDER/MuJoCo rollouts around the geometric pinch."""
from sandwich_pinch import *
import multiprocessing as mp, subprocess
sys.path.insert(0,str(here.parent/'a1-slice-pinch'))
from pad_probe import measure
prior=dict(rig)
s=sys.argv[1];j=next(i for i,e in enumerate(row['events']) if e['side']==s);f=row['events'][j]['start'];I=np.arange(f,len(current));field=fields[j]
ev=next(q for q in recipe if q['side']==s);food=A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/ev['object']
zz=dict(np.load(out/'phase2/worker.npz'));current_shape=dict(np.load(out/'phase2'/(s+'.npz')))
if s=='R':
 from sandwich_load_search import modify
 ranking=read(out/'load-rerank.json');idx=min((i for i,v in ranking.items() if v),key=lambda i:ranking[i]['max_angle_deg']+.48*ranking[i]['max_error_mm'])
 origin=modify(np.array(read(out/'spider-load-search.json')[int(idx)][1]))
else:origin=current_shape
def candidate(u):
    u=np.clip(np.asarray(u),-2.5,2.5);D={k:v.copy() for k,v in origin.items()};D['M'][:3,3]+=np.array([.003,.0006,.004])*u[:3]
    ids=finger_bones(s);th=ids[0];vec=matrot(tr(rest[th,:3,:3])@D['shape'][0]);vec[0]+=u[3:6]*.07;D['shape'][0]=rest[th,:3,:3]@mats(clipped(vec,np.deg2rad([67.8,54.8,64.8])[:,None]))
    for i in (1,2):
        q=D['shape'][1:,i];rel=tr(rest[ids[1:,i],:3,:3])@q
        a=deg(np.arctan2(-rel[:,0,1],rel[:,0,0]))*(1 if s=='R' else -1)
        D['shape'][1:,i]=rest[ids[1:,i],:3,:3]@axisrot([0,0,1 if s=='R' else -1],np.deg2rad(np.clip(a+2*u[5+i],.1,84.8 if i==1 else 64.8)))
    return D
def trial(u):
    D=candidate(u);x=zz['local'][I].copy();x[:,finger_bones(s),:3,:3]=D['shape']
    g=fk(x,parents,world);g[:,:,:3,3]+=mv(field.T[I,:3,:3],D['M'][:3,3]-current_shape['M'][:3,3])[:,None]
    sk=skins[s];sub=I[::5];sd=field.query(whole_skin(g[::5],sk),sub);depth=float(max(0,-1000*sd.min()))
    if hits_all(g[:1],sk)[0] or depth>4:return -210.-depth,None
    T=field.T[f];v=(sk.points(g[0])-T[:3,3]*1000)@T[:3,:3];conf=dict(ev,distal_targets_mm=v[D['indices']].reshape(5,6,3).mean(1).tolist())
    try:r=measure(zz,food,conf,prior,s,4.5,g_override=g,feedback=True,whole_hold=True)
    except RuntimeError:return -195,None
    miss=max(0,r['max_angle_deg']-17)+max(0,r['max_error_mm']-21)*.7
    return float(-min(135,miss)-45*(1-r['load_contact_frames']/len(I))-.04*r['max_angle_deg']-depth*.1),r
if __name__=='__main__':
    ssh=['ssh','-o','ControlPath=/tmp/a1-full-%C','aliyun','cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" '+('8133' if s=='R' else '4325')]
    proc=subprocess.Popen(ssh,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True);samples=[]
    with ProcessPoolExecutor(5,mp_context=mp.get_context('fork')) as pool:
        for line in proc.stdout:
            if line.startswith('SAMPLES '):
                params=json.loads(line[8:]);scores=[]
                for u,(q,r) in zip(params,pool.map(trial,params)):
                    scores.append(q);samples.append((q,u,r))
                proc.stdin.write(json.dumps(scores)+'\n');proc.stdin.flush()
                best=max(samples,key=lambda p:p[0]);print(s,best,flush=True)
                (out/('whole-search-'+s+'.json')).write_text(json.dumps(samples))
                if best[2] and best[2]['passed']:np.savez(out/('physical-'+s+'.npz'),**candidate(best[1]))
    assert proc.wait()==0
