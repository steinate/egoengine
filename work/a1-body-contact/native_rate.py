"""Project isolated speed violations in anatomical arm angles while retaining contact elsewhere."""
from bounded_refit import *
from qualify_digit_fit import certify
def solve(k,srcnum,num):
    src=root/'candidates'/str(srcnum)/k;dst=root/'candidates'/str(num)/k
    d=dict(np.load(src/'worker.npz'));l=d['local'];G=h.fk(l,d['world_transform'])
    for s in 'LR':
        ix,_=arm(h,l,G,s);q=params(h,l,ix);q=project(q,h,ix)
        for _ in range(55):
            mats0=mats(q);done=True
            for ji,sl in enumerate([slice(0,2),slice(2,5),slice(5,7),slice(7,10)]):
                j=ix[ji];rot=mats0[:,ji];delta=np.zeros_like(q[:,sl])
                for lag,hcap in [(1,h.cap[j,1]),(15,h.cap[j,2])]:
                    a=geo(rot[:-lag].transpose(0,2,1)@rot[lag:]);excess=np.maximum(0,1-(hcap-.015)/np.maximum(a,1e-9))
                    if excess.max()==0:continue
                    done=False;v=(q[lag:,sl]-q[:-lag,sl])*(.47*excess)[:,None]
                    delta[:-lag]+=v;delta[lag:]-=v
                q[:,sl]+=delta
            q=project(q,h,ix)
            if done:break
        l[:,ix,:3,:3]=h.rest[ix,:3,:3]@mats(q)
    dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),speed_source=srcnum))
    inspect(k,dst/'worker.npz','audits/'+str(num));check(k,dst,num);certify(k,num,True)
if __name__=='__main__':solve(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
