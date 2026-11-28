"""Rank native slice poses by palmar contact on the appropriate face and exact mesh intersections."""
from sandwich_pinch import *
import subprocess
def grade(s,base,params):
    j=next(j for j,e in enumerate(row['events']) if e['side']==s);event=row['events'][j];f=event['start']+4;ff=fields[j];F=ff.T[f];sk=skins[s];ids=finger_bones(s);M=base['M'].copy();param=base['parameters'].copy();noise=np.asarray(params).clip(-3,3)
    param[27:]=np.clip(param[27:]+noise[:4]*6,-9.8,9.8)
    param[15:27:3]=np.clip(param[15:27:3]+noise[4:]*5,.1,np.array(angular['MCP_max'])-.2)
    x=current[f:f+1].copy();shape=base['shape'].copy();shape[1:,:,]=rest[ids[1:],:3,:3]@axisrot([0,0,1 if s=='R' else -1],np.deg2rad(param[15:27].reshape(4,3)))
    shape[1:,0]=rest[ids[1:,0],:3,:3]@axisrot([1,0,0],np.deg2rad(param[27:]))@axisrot([0,0,1 if s=='R' else -1],np.deg2rad(param[15:27:3]))
    x[:,ids,:3,:3]=shape;gg=fk(x,parents,world);q=whole_skin(gg,sk)[0];wr=gg[0,jids(s)[2]];dq=(q-wr[:3,3])@wr[:3,:3];points=dq@M[:3,:3].T+M[:3,3]
    mask=hits_all(gg,sk)[0];n=base['normal'];target=base['indices'].reshape(5,-1);sgn=np.array([1,-1,-1,-1,-1])[:,None]
    def local_sd(v):return ff.query((v@F[:3,:3].T+F[:3,3])[None],[f])[0]*1000
    d=local_sd(points);dist=d[target];norm=(local_sd(points[target.ravel()]+.00065*n)-local_sd(points[target.ravel()]-.00065*n)).reshape(target.shape)/1.3
    gap=np.where(sgn*norm>.22,abs(dist),np.maximum(5,abs(dist)));gap=np.sort(gap,axis=1)[:,2]
    score=-(max(0,-d.min()-1)*4+gap[0]*2+np.mean(gap[1:])+max(gap)*.65+int(mask).bit_count()*35)
    return score,dict(base,shape=shape,parameters=param),mask,gap,-d.min()
def search(s):
    rng=np.random.default_rng(2701);seeds=[dict(np.load(out/'seeds'/('a1-s'+s+str(i)+'.npz'))) for i in range(1,9)]
    candidates=[]
    for seed in seeds:
        for u in np.r_[np.zeros((1,8)),rng.normal(size=(220,8))]:
            score,conf,mask,_,_=grade(s,seed,u)
            if not mask:candidates.append((score,conf))
    score,seed=max(candidates,key=lambda x:x[0]);best=(score,seed)
    cmd=['ssh','-o','ControlPath=/tmp/a1-full-%C','aliyun','cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" 2942']
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    for line in proc.stdout:
        if line.startswith('SAMPLES '):
            scores=[]
            for u in json.loads(line[8:]):
                score,c,mask,gap,depth=grade(s,seed,u);scores.append(score)
                if not mask and score>best[0]:best=(score,c)
            proc.stdin.write(json.dumps(scores)+'\n');proc.stdin.flush()
    assert proc.wait()==0
    c=best[1];print(s,grade(s,c,np.zeros(8))[2:],flush=True);np.savez(out/(s+'.npz'),**c)
if __name__=='__main__':
    for s in 'LR':search(s)
