"""Use the pinned upstream SPIDER sampler to remove crossings along pinch closure.

The rollout is native skin FK and mesh intersection checks, not SPIDER's
original environment. The upstream sampling update itself is unmodified.
"""
from precision_contact import *
from cube_render import SSH
import subprocess


def search(k, filename='event-0-pinch-stance1.npz'):
    c=Precision(k,0);out=dest/'affordance-review'/k
    path=out/filename;cf=dict(np.load(path))
    up=c.O[c.a,:3,:3].T@np.array([0.,0.,1.])
    F=c.field;floor=((np.argwhere(F.d<0)/F.scale+F.lo)@up).min()*1000
    def evaluate(u):
        u=np.clip(u,-3,3);t=cf['open_parameters'].copy()
        t[27:]=np.clip(t[27:]+np.array(u[:4])*3.,-9.7,9.7)
        t[6:9]+=np.array(u[4:7])*.13
        t[17]=np.clip(t[17]+u[7]*9,0,59)
        v,sh,B=c.shape(t);M=cf['open_M']
        v=v@M[:3,:3].T+M[:3,3]*1000
        seq=np.repeat(rest[None],41,axis=0)
        seq[:,c.ids,:3,:3]=qslerp(np.broadcast_to(sh,(41,*sh.shape)),cf['shape'],np.linspace(0,1,41)[:,None,None,None])
        globals=fk(seq,parents,np.eye(4));bits=hits_all(globals,c.sk);palm=palm_hits(globals,c.sk)
        clear=c.sd(v).min();bottom=(v@up-floor).min()
        gap=np.array([c.sd(v[p]).min() for p in c.pads[:len(cf['targets'])]])
        score=-35*(np.count_nonzero(bits)+np.count_nonzero(palm))-60*max(0,2-clear)-60*max(0,.5-bottom)-sum(abs(gap-7))*.5-.05*sum(np.array(u)**2)
        result=dict(open_parameters=t,open_shape=sh,open_cross_frames=np.flatnonzero(bits),open_palm_cross_frames=np.flatnonzero(palm),open_object_clearance_mm=clear,open_support_clearance_mm=bottom)
        return float(score),result
    p=subprocess.Popen([*SSH,'cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" 48112'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    best=evaluate(np.zeros(8));trials=[]
    for line in p.stdout:
        if line.startswith('SAMPLES '):
            samples=json.loads(line[8:]);results=[evaluate(u) for u in samples]
            best=max([best,*results],key=lambda r:r[0]);trials.extend([[u,r[0]] for u,r in zip(samples,results)])
            p.stdin.write(json.dumps([r[0] for r in results])+'\n');p.stdin.flush()
        elif line.startswith('RESULT '):best=max(best,evaluate(json.loads(line[7:])),key=lambda r:r[0])
    assert p.wait()==0 and len(trials)==48
    np.savez_compressed(path,**dict(cf,**best[1]))
    (out/(path.stem+'-spider.json')).write_text(json.dumps(dict(commit='1d607af226dcb5aeb8c1013335732ab513fff125',seed=48112,scores=trials,score=best[0],cross_frames=best[1]['open_cross_frames'].tolist(),scope='native FK closure; physical rollout required separately')))
    print(k,'SPIDER closure',best[0],best[1]['open_cross_frames'],best[1]['open_object_clearance_mm'],best[1]['open_support_clearance_mm'],flush=True)

if __name__=='__main__':search(*sys.argv[1:])
