"""SPIDER sampling of native pinch controls scored by passive acquisition/lift.

Friction, source mass and actuator bounds are fixed across candidates. A successful
proxy rollout still needs complete scene collision, anatomical and visual gates.
"""
from precision_load import *
from cube_render import SSH
import subprocess
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


def evaluate(u):
    u=np.clip(u,-2.5,2.5);cf=dict(grip);t=cf['parameters'].copy()
    t[15:27]=np.clip(t[15:27].reshape(4,3)+np.array(u[3:6])*3.5,0,[64,80,59]).ravel()
    t[12:15]+=np.array([0.,u[6]*.1,0.])
    _,sh,B=c.shape(t);cf['shape']=sh;cf['parameters']=t
    f=np.arange(len(base));closed=ease((f-c.a+23)/21)*ease((c.b+14-f)/15)
    y=base.copy();y[:,c.ids,:3,:3]=qslerp(y[:,c.ids,:3,:3],sh,closed[:,None,None,None])
    shift=mv(c.O[:,:3,:3],np.array(u[:3])*.0012)*ease((f-c.a+40)/34)[:,None]
    cl=parents[jids(c.s)[0]];y[:,cl,:3,3]+=mv(tr(G0[:,parents[cl],:3,:3]),shift)
    G=fk(y,parents,c.z['world_transform']);ii=np.arange(c.a,c.b)
    depth=float(-c.field.query(whole_skin(G[ii],c.sk),ii).min()*1000)
    cross=int(np.count_nonzero(hits_all(G,c.sk)));lim,bad=limits(y,G,c.s)
    force=float(np.clip(2.5+u[7]*1.5,.2,6.))
    if cross or bad.any() or depth>4:
        return float(-1000-50*cross-50*max(0,depth-4)),None,dict(depth_mm=depth,cross=cross,limits=int(bad.sum()))
    r,_=trial(c,y,cf,force)
    score=20*r['contact_fraction']+10*min(1,r['rise_from_rest_mm']/max(1,r['reference_rise_mm']))-.10*r['max_carry_error_mm']-.05*r['max_carry_rotation_deg']
    return float(score),y,dict(r,depth_mm=depth,cross=cross,elbow=lim['肘横移'])


def run(k,seed='event-0-pinch-stance1'):
    global c,grip,base,G0
    c=PinchMotion(k,0);out=dest/'affordance-review'/k;grip=dict(np.load(out/(seed+'.npz')));base=np.load(out/(seed+'-motion.npz'))['local'];G0=fk(base,parents,c.z['world_transform'])
    os.environ['PINCH_SOFT_FINGER_TORSION_M']='.002'
    p=subprocess.Popen([*SSH,'cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" 61241'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    records=[];best=(-float('inf'),None,None)
    with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
        for line in p.stdout:
            if line.startswith('SAMPLES '):
                samples=json.loads(line[8:]);rr=list(pool.map(evaluate,samples))
                for u,res in zip(samples,rr):records.append(dict(control=u,score=res[0],result=res[2]))
                best=max([best,*rr],key=lambda t:t[0]);p.stdin.write(json.dumps([r[0] for r in rr])+'\n');p.stdin.flush()
                print('round',len(records),'best',best[0],best[2],flush=True)
            elif line.startswith('RESULT '):
                u=json.loads(line[7:]);r=evaluate(u);records.append(dict(control=u,score=r[0],result=r[2]));best=max(best,r,key=lambda t:t[0])
    assert p.wait()==0 and len(records)==49
    (out/(seed+'-physics-spider.json')).write_text(json.dumps(dict(commit='1d607af226dcb5aeb8c1013335732ab513fff125',seed=61241,model='passive object; native force-limited links; condim4; torsion .002m; mu .65',records=records),indent=2))
    if best[1] is not None:np.savez_compressed(out/(seed+'-physics-candidate.npz'),**dict(c.z,local=best[1]))

if __name__=='__main__':run(*sys.argv[1:])
