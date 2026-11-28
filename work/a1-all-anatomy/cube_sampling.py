"""Rank native contact patches with the upstream SPIDER sampling optimizer."""
from cube_grip import *
import subprocess
def perturb(c,cf,u):
    m=cf['M'].copy();t=cf['parameters'].copy();u=np.clip(u,-2.5,2.5)
    t[27:]=np.clip(t[27:]+u[:4]*2.9,-9.65,9.65)
    t[15:27]=np.clip(t[15:27].reshape(4,3)+u[4:6].repeat(2)[:,None]*[1.5,2.2,1.8],1,[67.5,84,64]).ravel()
    m[:3,3]+=cf['normals'][0]*u[6]*.0009+[0,0,u[7]*.0013]
    v,sh,B=c.shape(t);v=v@m[:3,:3].T+m[:3,3]*1000;sd=c.sd(v);ar=[]
    for gp,n,tar in zip([*c.pads,c.palm],cf['normals'],cf['targets']):
        mask=(abs(sd[gp])<=2.5)&(abs((v[gp]-tar)@n)<3.5);ar.append(float(c.area[gp][mask].sum()))
    hit=int(hits_all(B[None],c.sk)[0]);minz=v[:,2].min()+c.half[2];depth=-sd.min()
    score=min(ar[0],90)*.1+sum(min(q,75) for q in ar[1:4])*.08+min(ar[5],150)*.11-max(0,depth-2.0)*11-max(0,-minz)*5-100*bool(hit)
    return score,dict(cf,M=m,shape=sh,parameters=t,area=ar,hits=hit,depth=depth,score=score)
def search(c):
    evaluate=lambda cf,u:perturb(c,cf,u)
    rng=np.random.default_rng(4321);bank=[]
    for i in range(8):
        cfg=dict(np.load(c.out/(c.s+'-'+str(i)+'.npz')));bank.append(cfg)
    for idx,cf in enumerate(bank):
        best=max((evaluate(cf,u) for u in np.r_[np.zeros((1,8)),rng.normal(size=(100,8))]),key=lambda x:x[0]);bank[idx]=best[1]
    parent=max(bank,key=lambda p:p['score']);best=(parent['score'],parent)
    seed=(1234 if c.s=='L' else 5442)+int(c.key.endswith('left_right'))
    p=subprocess.Popen(['ssh','-S','/tmp/a1-cube-master','-o','ProxyCommand=none','aliyun','cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" '+str(seed)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    runs=[]
    for msg in p.stdout:
        if msg.startswith('SAMPLES '):
            items=[evaluate(parent,u) for u in json.loads(msg[8:])];sc=[r[0] for r in items];p.stdin.write(json.dumps(sc)+'\n');p.stdin.flush();best=max([best,*items],key=lambda t:t[0]);runs.extend(zip(json.loads(msg[8:]),sc))
        elif msg.startswith('RESULT '):best=max(best,evaluate(parent,json.loads(msg[7:])),key=lambda t:t[0])
    assert p.wait()==0 and len(runs)==48
    (c.out/(c.s+'-spider.json')).write_text(json.dumps(dict(seed=seed,official_commit='1d607af226dcb5aeb8c1013335732ab513fff125',sample_scores=runs)))
    print(c.key,c.s,best[1]['area'],best[1]['depth'],best[1]['hits'],flush=True);assert not best[1]['hits']
    np.savez_compressed(c.out/(c.s+'-grip.npz'),**best[1])
if __name__=='__main__':search(Cube(sys.argv[1],sys.argv[2]))
