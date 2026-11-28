"""Distribute any residual angular step across its neighboring frames; audit the resulting contact."""
from body import *
from validate import check
from scipy.spatial.transform import Rotation

def smooth(k, source, dest):
    src=root/'candidates'/str(source)/k
    dst=root/'candidates'/str(dest)/k
    data=dict(np.load(src/'worker.npz'))
    local=data['local']; n=len(local)
    for side in 'LR':
        j=h.idx(side+'_Hand');step=np.deg2rad(h.cap[j,1]-.04)
        rot=local[:,j,:3,:3].copy()
        for _ in range(120):
            moves=Rotation.from_matrix(rot[:-1].swapaxes(1,2)@rot[1:]).as_rotvec()
            lengths=np.linalg.norm(moves,axis=1)
            if lengths.max()<=step+.00001:break
            correction=moves*(.49*np.maximum(0,1-step/np.maximum(lengths,1e-15)))[:,None]
            adjustment=np.zeros((n,3));adjustment[:-1]+=correction;adjustment[1:]-=correction
            rot=rot@Rotation.from_rotvec(adjustment).as_matrix()
        local[:,j,:3,:3]=rot
    dst.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dst/'worker.npz',**data)
    solver=read(src/'solver.json');solver['wrist_angular_step_projection']=dict(source=source,margin_deg=.04)
    write(dst/'solver.json',solver);inspect(k,dst/'worker.npz','audits/'+str(dest));check(k,dst,dest)
if __name__=='__main__':smooth(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
