from pinch import *
from joints import geo
import shutil
def finish(k):
 old=ROOT/'planes/final'/k;new=ROOT/'planes_final/final'/k;new.mkdir(parents=True,exist_ok=True);cfg=read(old/'pinch.json');d=dict(np.load(old/'worker.npz'));l=d['local'];h=Rig(RUN);s=cfg['side'];joint=[h.idx(s+'_'+x) for x in ['Clavicle','Upperarm','Forearm','Hand']];fr=np.arange(len(l));steps=[]
 for n in range(12):
    r=h.fk(l,d['world_transform'])[:,joint[-1],:3,:3];over=geo(r[1:]@r[:-1].transpose(0,2,1))>6.85;bad=np.flatnonzero(over)
    if not len(bad):break
    w=np.exp(-.5*((fr[:,None]-bad[None,:]-.5)/4)**2).max(1);steps.append(bad.tolist())
    for j in joint:
        x=logrot(h.rest[j,:3,:3].T@l[:,j,:3,:3]);l[:,j,:3,:3]=h.rest[j,:3,:3]@exp(x+w[:,None]*(gaussian_filter1d(x,2.8,axis=0,mode='nearest')-x))
 bad={h.idx(name) for name,row in evaluate(h,l).items() if row['max_excess_deg']>.05}
 restore(h,l,s,bad)
 np.savez_compressed(new/'worker.npz',**d);cfg.update(post_filter='finish.py',smoothed_transitions=steps,output_sha256=sha(new/'worker.npz'));write(new/'pinch.json',cfg)
if __name__=='__main__':finish(sys.argv[1])
