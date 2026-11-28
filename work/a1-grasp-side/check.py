from targets import *
from refine import inspect
from verify import run_check
from joint_axes import evaluate
from shoulder import humeral
from hashlib import sha256
def audit(k,name,side,version):
 m,old,h,G,e,b,end,tri,T,c,u=frames(k,name,side);dr=out/version/'final'/k;d=dict(np.load(dr/'worker.npz'));g=h.fk(d['local'],d['world_transform']);t=np.load(run/'a1-recorded-camera/tasks'/k/'extrinsics.npz')['timestamp_s'];o=np.load(m['worker']);base=h.fk(o['local'],o['world_transform'])
 for s in 'LR':
    link=out/version/('skin-'+s+'.npz')
    if not link.exists():
       try: link.symlink_to(src/link.name)
       except FileExistsError: pass
 ck=inspect(h,run,k,d,base,t,m);ck.update(sha256=sha256((dr/'worker.npz').read_bytes()).hexdigest(),source_sha256=m['worker_sha256'],method='object-relative ipsilateral grasp');write(dr/'check.json',ck);run_check(run,out/version,k);v=read(dr/'verify.json');ax=evaluate(h,d['local']);write(dr/'axes.json',dict(worker=ck['sha256'],before=evaluate(h,old['local']),after=ax))
 info={}
 for label,gg in [('before',G),('after',g)]:
    w,p=pose(h,gg,side);right=normal(h,gg)*(1 if side=='R' else -1);dx=((p-c)*right).sum(1)*1000;wx=((w-c)*right).sum(1)*1000
    info[label]=dict(wrist_mm=float(wx[b]),palm_mm=float(dx[b]),approach_mm=float(np.median(dx[max(0,b-12):b+1])),entry_mm=dx[max(0,b-20):b+1:4].round(1).tolist())
 qa=dict(info=info,limits=ck['limits_ok'],axes=max(x['max_excess_deg'] for x in ax.values()),humerus={s:float(abs(humeral(h,d['local'],s)).max()) for s in 'LR'},validation=v);write(dr/'side-validation.json',qa);print(k,qa,flush=True)
if __name__=='__main__':audit(*sys.argv[2:6])
