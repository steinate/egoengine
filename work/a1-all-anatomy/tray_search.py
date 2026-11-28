"""Tune millimetre-scale grip pressure and wrist placement on the free loaded tray."""
from tray_motion import *
from cube_render import SSH
import subprocess
def controls(c,u):
    f=np.arange(len(c.O));b=ease((f-c.a+48)/35);delta=np.asarray(u[:6]).reshape(2,3).clip(-2,2)*[.0014,.0019,.0025]
    return np.stack([mv(c.O[:,:3,:3],v)*b[:,None] for v in delta]),float(np.clip(2.7+u[6]*1.8,.3,7))
def evaluation(uu):
    u=np.array(uu);d,force=controls(ctx,u);m=dict(geo)
    for i,s in enumerate('LR'):
        for n in geo:
            if n.startswith('after_pos_'+s+'_'):m[n]=geo[n]+d[i,ctx.a-46:]
    t=trial(ctx,m,cargo,force);r=t['tray'];ps=t['cargo'].values();score=-(r['max_carry_error_mm']*.45+r['max_carry_rotation_deg']*.6+max(p['max_position_error_mm'] for p in ps)*.65+max(p['max_rotation_error_deg'] for p in ps)*.6+120*(1-min(p['support_fraction'] for p in ps))+35*(1-r['contact_fraction']))*.07
    return u.tolist(),score,t
def search(k):
 global ctx,geo,cargo
 ctx=Tray(k,'L');o=ctx.out
 if not (o/'pre-search.npz').exists():
    import shutil
    shutil.copy(o/'worker.npz',o/'pre-search.npz');shutil.copy(o/'selection.json',o/'pre-search.json')
 x=np.load(o/'pre-search.npz')['local'];geo,cargo=scene(ctx,x);W=ctx.z['world_transform'];G=fk(x,parents,W);runs=[]
 p=subprocess.Popen([*SSH,'cd '+remote+' && bash ../run_env41.sh "$PWD/spider_feedback.py" 6248'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
 with ProcessPoolExecutor(6,mp_context=mp.get_context('fork')) as pool:
    for msg in p.stdout:
        if msg.startswith('SAMPLES '):
            rr=list(pool.map(evaluation,json.loads(msg[8:])));runs.extend(rr);p.stdin.write(json.dumps([t[1] for t in rr])+'\n');p.stdin.flush()
        elif msg.startswith('RESULT '):runs.append(evaluation(json.loads(msg[7:])))
 assert p.wait()==0 and len(runs)==49
 best=sorted(runs,key=lambda u:(not u[2]['passed'], -u[1]));(o/'spider.json').write_text(json.dumps(dict(seed=6248,commit='1d607af226dcb5aeb8c1013335732ab513fff125',evaluations=runs)))
 for u,score,t in best:
    y=x.copy();d,force=controls(ctx,u)
    for i,s in enumerate('LR'):
        cl=parents[jids(s)[0]];y[:,cl,:3,3]+=mv(tr(G[:,parents[cl],:3,:3]),d[i])
    m,cargo2=scene(ctx,y);ret=trial(ctx,m,cargo2,force)
    if not ret['passed']:continue
    np.savez_compressed(o/'optimized.npz',**dict(ctx.z,local=y));(o/'solution.json').write_text(json.dumps(dict(read(o/'pre-search.json'),u=u,positive=ret,negative=trial(ctx,m,cargo2,force,True))));print('FOUND',k,u,ret,flush=True);return
 print('closest',best[0],flush=True)
if __name__=='__main__':search(sys.argv[1])
