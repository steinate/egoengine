"""SPIDER's official sampled controls are scored against native skin, digit collisions and the table."""
from cloth_verify import *
import subprocess
keys=['fold_towels','fold_short_pants','fold_short_shirts']
def apply(x,s,param):
    ids=finger_bones(s)[2:];u=np.clip(param,-2.5,2.5);sg=1 if s=='R' else -1
    a=angles(x,rest,names,s)[:,1:];adjust=np.c_[3*u[:3],4*u[3:6],3*u[3:6]];a=np.clip(a+adjust,1,np.array([74,80,59]))
    rel=tr(rest[ids[:,0],:3,:3])@x[:,ids[:,0],:3,:3];spread=deg(np.arctan2(-rel[:,:,1,2],rel[:,:,2,2]));spread=np.clip(spread+np.r_[u[6],(u[6]+u[7])/2,u[7]]*2.1,-9.8,9.8)
    Q=axisrot([0,0,sg],np.deg2rad(a));Q[:,:,0]=axisrot([1,0,0],np.deg2rad(spread))@Q[:,:,0];x[:,ids,:3,:3]=rest[ids,:3,:3]@Q
    return x
def search(s):
    holds={};hist={k:[] for k in keys};sk=skins[s]
    for k in keys:
        c=Fold(k);x=np.load(c.o/'worker.npz')['local'];g=fk(x,parents,c.W);v=whole_skin(g,sk)
        floor=v[:,:,2].min(1);ii=np.unique(np.r_[floor.argmin(),np.argsort(floor)[:70:3],np.arange(0,len(x),31)])
        holds[k]=(c,x[ii].copy(),ii)
    def trial(u):
        nums=[]
        for k,(c,x,ii) in holds.items():
            X=apply(x.copy(),s,u);G=fk(X,parents,c.W);v=whole_skin(G,sk)
            f=np.maximum(0,(c.top-v[:,:,2].min(1))*1000+.6);cross=int((hits_all(G,sk)!=0).sum())
            score=-float(f.max()*1.8+np.mean(f**2)*.5+cross*130+np.sum(np.array(u)**2)*.015)
            hist[k].append(dict(u=u,score=score,cross=cross));nums.append(score)
        return float(np.mean(nums))
    cmd=['ssh','-S','/tmp/a1-fold-control','-o','ProxyCommand=none','aliyun','cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" '+str(1119+(s=='R'))]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    trial([0.]*8)
    for line in proc.stdout:
        if line.startswith('SAMPLES '):
            scores=[trial(u) for u in json.loads(line[8:])];proc.stdin.write(json.dumps(scores)+'\n');proc.stdin.flush()
        elif line.startswith('RESULT '):trial(json.loads(line[7:]))
    assert proc.wait()==0 and all(len(z)>=50 for z in hist.values())
    for k,items in hist.items():
        item=max(items,key=lambda q:q['score']);print(s,k,item,flush=True)
        (ROOT/k/('spider-'+s+'.json')).write_text(json.dumps(dict(commit='1d607af226dcb5aeb8c1013335732ab513fff125',sampling_sha256='a6797377a4040ef61f16871331761241891f3009723cddbffbb03449c160ba34',seed=1119+(s=='R'),selected=item,all=items)))
if __name__=='__main__':search(sys.argv[1])
