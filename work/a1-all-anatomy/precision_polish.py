"""Refine closed native finger poses with the unmodified upstream SPIDER updater.

Only the sampler is upstream; the collision/contact rollout is our Worker FK.
This geometric filter does not claim a dynamic grasp or full-scene success.
"""
from precision_contact import *
from cube_render import SSH
import subprocess


def search(key,filename):
    from candidate_event import resolve_event
    c=Precision(key,resolve_event(key,filename));out=dest/'affordance-review'/key;path=out/filename
    base=dict(np.load(path));seed=base['parameters'].copy();M=base['M']
    def evaluate(values):
        values=np.clip(values,-3,3);t=seed.copy()
        t[27:]=np.clip(t[27:]+values[:4]*2.,-8,8)
        t[6:9]+=values[4:7]*.10
        t[17]=np.clip(t[17]+values[7]*7.,0,59)
        v,sh,B=c.shape(t);world=v@M[:3,:3].T+M[:3,3]*1000
        sd=c.sd(world);bits=int(hits_all(B[None],c.sk)[0]);palm=int(palm_hits(B[None],c.sk)[0])
        area=np.array([c.area[p][abs(sd[p])<2.5].sum() for p in c.pads])
        contact_count=len(base['targets'])
        gap=np.array([abs(sd[p]).min() for p in c.pads[:contact_count]])
        spread=np.max(np.ptp(t[15:27].reshape(4,3),axis=0))
        measured=contact_patch_metrics(c,world,base['targets'])
        score=-4000*(bits.bit_count()+palm.bit_count())-120*max(0,-sd.min()-3.)
        score-=40*np.maximum(gap-1.5,0).sum()+8*np.maximum(20-area[:contact_count],0).sum()
        score-=5*max(0,spread-12)+.02*np.sum(values**2)
        score-=500*max(0,measured['measured_normal_dot']+.6)
        score-=10*np.maximum(measured['measured_target_error_mm']-3,0).sum()
        result=dict(parameters=t,shape=sh,cross=bits,palm_cross=palm,depth=float(-sd.min()),area=area,**measured)
        return float(score),result
    process=subprocess.Popen([*SSH,'cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" 48112'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    best=evaluate(np.zeros(8));trials=[]
    for line in process.stdout:
        if line.startswith('SAMPLES '):
            samples=json.loads(line[8:]);results=[evaluate(np.asarray(u)) for u in samples]
            best=max([best,*results],key=lambda r:r[0]);trials.extend([[u,r[0]] for u,r in zip(samples,results)])
            process.stdin.write(json.dumps([r[0] for r in results])+'\n');process.stdin.flush()
        elif line.startswith('RESULT '):best=max(best,evaluate(np.asarray(json.loads(line[7:]))),key=lambda r:r[0])
    assert process.wait()==0 and len(trials)==48
    name=path.stem+'-polished';result=dict(base,**best[1])
    # Any old aperture belongs to a different closed hand and must be re-solved.
    result={k:v for k,v in result.items() if not k.startswith('open_')}
    np.savez_compressed(out/(name+'.npz'),**result)
    receipt=dict(upstream_commit='1d607af226dcb5aeb8c1013335732ab513fff125',
        seed=48112,scores=trials,score=best[0],source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        cross=int(result['cross']),depth_mm=result['depth'],contact_area_mm2=result['area'].tolist(),
        scope='native FK closed pose only; open path, whole arm and passive dynamics untested',state='candidate')
    (out/(name+'.json')).write_text(json.dumps(receipt,indent=2))
    print(key,name,'cross',receipt['cross'],'depth',receipt['depth_mm'],'area',receipt['contact_area_mm2'],flush=True)


if __name__=='__main__':search(*sys.argv[1:])
