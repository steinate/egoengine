"""Slide the parked shoulder slightly away from the nearest table face while preserving the working grip."""
from clear_table import *
def solve(k,srcnum,num):
    src=root/'candidates'/str(srcnum)/k;dst=root/'candidates'/str(num)/k;d=dict(np.load(src/'worker.npz'));ref=dict(np.load(reg/k/'worker.npz'))
    G,H=[h.fk(x['local'],x['world_transform']) for x in [d,ref]];cfg=read(reg/k/'config.json');eq,top=table(cfg['views'][cfg['default_view']]['input'])
    planes=np.vstack([np.c_[eq[:,:2],np.zeros(len(eq)),eq[:,2]],[0,0,1,-top]])
    for s in 'LR':
        if cfg['idle_arm_solution']['sides'][s]['contacts']:continue
        M=sparse.load_npz(run/'a1-idle-review'/(s+'.npz'));delta=np.zeros(3)
        for _ in range(3):
            for i in range(0,len(G),2):
                A=(cloud(M,G[i])+delta)@planes[:,:3].T+planes[:,3];p=A.max(1).argmin();j=A[p].argmax()
                prior=min(0,(cloud(M,H[i])@planes[:,:3].T+planes[:,3]).max(1).min())
                if A[p,j]<prior:delta+=planes[j,:3]*(prior-A[p,j]+.001)
        j=h.idx(s+'_Clavicle');d['local'][:,j,:3,3]+=(G[:,h.parents[j],:3,:3].transpose(0,2,1)@delta)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),standby_adjustment_m=delta.tolist()))
    inspect(k,dst/'worker.npz','audits/'+str(num));check(k,dst,num);certify(k,num,True)
if __name__=='__main__':solve(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
