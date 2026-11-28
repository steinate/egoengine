"""Find the smallest time-continuous finger correction that reaches the second contact surface."""
from close_digits import *
from qualify_digit_fit import certify
def blend(k,number,amount):
    src=root/'final'/k;fit=root/'digit-fits/50'/k;dst=root/'digit-fits'/str(number)/k
    d=dict(np.load(src/'worker.npz'));l=d['local'];r=np.load(fit/'worker.npz')['local']
    for j,name in enumerate(h.names):
        if not any(x in name for x in ('Thumb','Index','Mid','Ring','Pinky')):continue
        a=l[:,j,:3,:3];delta=R.from_matrix(a.transpose(0,2,1)@r[:,j,:3,:3]).as_rotvec()
        l[:,j,:3,:3]=a@R.from_rotvec(delta*amount).as_matrix()
    for s in 'LR':finger(h,l,s)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(fit/'solver.json'),finger_blend=amount))
    inspect(k,dst/'worker.npz','audits/'+str(number));check(k,dst,number);inspect_grasp(k,dst);certify(k,number)
if __name__=='__main__':blend(sys.argv[1],int(sys.argv[2]),float(sys.argv[3]))
