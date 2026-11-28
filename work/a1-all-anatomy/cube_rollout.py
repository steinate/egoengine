"""Use upstream SPIDER sampling with a native hand, gravity and an undriven target."""
from cube_screen import *
from cube_render import SSH
import subprocess,shutil
def apply(c,x,u):
 u=np.clip(u,-2.8,2.8);x=x.copy();f=np.arange(len(x));ww=ease((f-c.a+44)/23)*ease((c.b+20-f)/20)
 G=fk(x,parents,c.z['world_transform']);w=c.w;cl=parents[jids(c.s)[0]]
 F=c.O[f.clip(0,c.b-1)];A=F[:,:3,:3];t=ww[:,None]
 Q=A@mats(t*u[3:6]*.075)@tr(A)
 diff=mv(Q-np.eye(3),G[:,w,:3,3]-F[:,:3,3])+mv(A,t*u[:3]*.0028)
 x[:,cl,:3,3]+=mv(tr(G[:,parents[cl],:3,:3]),diff)
 # Apply small changes in the shoulder frame to preserve native wrist and elbow limits.
 j=jids(c.s)[0];P=G[:,parents[j],:3,:3];x[:,j,:3,:3]=tr(P)@Q@P@x[:,j,:3,:3]
 x[:,cl,:3,3]-=mv(tr(G[:,parents[cl],:3,:3]),mv(Q-np.eye(3),G[:,w,:3,3]-G[:,j,:3,3]))
 return x
def roll(u):
 x=apply(c,x0,np.array(u));pr=float(np.clip(2+u[6]*1.25,0,5))
 if support:
    x=clear_support(c,x);pr=float(np.clip(4.8+u[6]*2,0,9))
 r=trial(c,x,pr)
 score=-r['max_carry_rotation_deg']*.55-r['max_carry_error_mm']*.22-(1-r['contact_fraction'])*50-abs(r['object_rise_mm']-220)*.13
 return u,score,r
def clear_support(c,x):
 from scipy.ndimage import maximum_filter1d
 g=fk(x,parents,c.z['world_transform']);v=whole_skin(g,c.sk);f=np.arange(len(x));T=c.O[max(0,c.a-35)];z=(c.obj@T[:3,:3].T+T[:3,3])[:,2].min()
 pen=np.maximum(0,z+.0009-v[:,:,2].min(1))*ease((f-c.a+65)/16)*ease((c.b+18-f)/18)
 lift=smooth(maximum_filter1d(pen,5),1.4,axis=0,mode='nearest');cl=parents[jids(c.s)[0]];x[:,cl,:3,3]+=mv(tr(g[:,parents[cl],:3,:3]),lift[:,None]*np.array([0,0,1]))
 return x
def search(k,s,source):
 global c,x0,support
 support='support' in source
 c=Stack(k,s);base=c.out;src=(base/source) if '/' in source else (base/'screen'/source);o=base/'rollout'/source.replace('/','_');o.mkdir(exist_ok=True,parents=True);c.out=o
 for kind in ['grip','open']:shutil.copy(src/(s+'-'+kind+'.npz'),o)
 x0=np.load(src/'worker.npz')['local']
 p=subprocess.Popen([*SSH,'cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" 21477'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True);runs=[]
 with ProcessPoolExecutor(4,mp_context=mp.get_context('fork')) as pool:
    for line in p.stdout:
        if line.startswith('SAMPLES '):
            v=list(pool.map(roll,json.loads(line[8:])));p.stdin.write(json.dumps([r[1] for r in v])+'\n');p.stdin.flush();runs+=v
        if line.startswith('RESULT '):runs.append(roll(json.loads(line[7:])))
 assert p.wait()==0 and len(runs)==49
 (o/'rollout.json').write_text(json.dumps(dict(source=source,seed=21477,samples=runs)))
 for u,sc,r in sorted(runs,key=lambda v:(not v[2]["passed"],-v[1])):
    x=apply(c,x0,np.array(u));x=clear_support(c,x) if support else x;g=fk(x,parents,c.z['world_transform']);q,bad=limits(x,g,s)
    if bad.any() or hits_all(g,c.sk).any():continue
    np.savez_compressed(o/'worker.npz',**dict(c.z,local=x));(o/'choice.json').write_text(json.dumps(dict(u=u,contacts=r)));print(k,source,r,flush=True);break
if __name__=='__main__':search(*sys.argv[1:])
