"""Distribute a world wrist speed excess across adjacent frames, then project the local wrist."""
from wrist_speed import *
from replan import euler,temporal
from qualify_digit_fit import certify
def correct(k,source,number):
    src=root/'candidates'/str(source)/k;dst=root/'candidates'/str(number)/k;d=dict(np.load(src/'worker.npz'));l=d['local'];g=h.fk(l,d['world_transform'])
    for s in 'LR':
        j=h.idx(s+'_Hand');rot=g[:,j,:3,:3].copy()
        if geo(rot[1:]@rot[:-1].transpose(0,2,1)).max()<6.95:continue
        for _ in range(90):
            for lag,limit in [(1,6.90),(15,71)]:
                rv=Rotation.from_matrix(rot[:-lag].transpose(0,2,1)@rot[lag:]).as_rotvec();mag=np.linalg.norm(rv,axis=1)
                change=rv*(.48*np.maximum(0,1-np.deg2rad(limit)/np.maximum(mag,1e-10)))[:,None]
                delta=np.zeros((len(g),3));delta[:-lag]+=change;delta[lag:]-=change;rot=rot@Rotation.from_rotvec(delta).as_matrix()
        parent=g[:,h.parents[j],:3,:3];angles=euler(h.rest[j,:3,:3].T@parent.transpose(0,2,1)@rot,'YXZ')
        make=lambda q: Rotation.from_euler('YXZ',q).as_matrix()
        angles=temporal(np.clip(angles,lo[-3:],hi[-3:]),make,h.cap[j,1]-.1,h.cap[j,2]-.3)
        l[:,j,:3,:3]=h.rest[j,:3,:3]@make(angles)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),world_rate_source=source))
    inspect(k,dst/'worker.npz','audits/'+str(number));check(k,dst,number);certify(k,number,True)
if __name__=='__main__':correct(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
