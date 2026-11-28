"""Restore world-space grasp orientation within wrist limits, with a smooth approach and release."""
from scapula import *
from replan import euler,temporal
from scipy.spatial.transform import Rotation as R
def align(k,source,number):
    src=root/'candidates'/str(source)/k;dst=root/'candidates'/str(number)/k
    d=dict(np.load(src/'worker.npz'));orig=dict(np.load(reg/k/'worker.npz'));g,g0=[h.fk(x['local'],x['world_transform']) for x in (d,orig)]
    frames=np.arange(len(g));cfg=read(reg/k/'config.json')
    for s in 'LR':
        j=h.idx(s+'_Hand');bld=lambda x:R.from_euler('YXZ',x).as_matrix()
        q=euler(h.rest[j,:3,:3].T@d['local'][:,j,:3,:3],'YXZ')
        want=euler(h.rest[j,:3,:3].T@g[:,h.parents[j],:3,:3].transpose(0,2,1)@g0[:,j,:3,:3],'YXZ')
        w=np.zeros(len(g))
        for b,z in cfg['idle_arm_solution']['sides'][s]['contacts']:w=np.maximum(w,np.clip(np.minimum(frames-b+36,z+35-frames)/36,0,1))
        delta=(want-q+np.pi)%(2*np.pi)-np.pi;q+=delta*(w*w*(3-2*w))[:,None];q=np.clip(q,lo[-3:],hi[-3:]);q=temporal(q,bld,3.97,39.7)
        m=bld(q);ang=R.from_matrix(m).as_rotvec();mag=np.linalg.norm(ang,axis=1);m=R.from_rotvec(ang*np.minimum(1,np.deg2rad(76.95)/np.maximum(mag,1e-12))[:,None]).as_matrix()
        d['local'][:,j,:3,:3]=h.rest[j,:3,:3]@m
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),wrist_source=source))
    fit(k,number,number+1)
if __name__=='__main__':align(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
