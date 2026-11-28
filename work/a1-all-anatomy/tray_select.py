"""Screen native digit triangles and signed contact on the two opposed sides of each lip."""
from tray_rim import *
def seek(job):
 k,s=job;c=Tray(k,s);bank=[];rng=np.random.default_rng(8262+int(s=='R'));u,e,w=jids(s)
 for i in [4,3,5,1,0,2]:
    cf=dict(np.load(c.out/(s+str(i)+'.npz')));M=cf['M'];tar=cf['targets'];norm=cf['normals'];orig=cf['parameters'][:31];best=-1e6
    for n in range(850):
        t=orig.copy();t[27:31]=np.clip(rng.uniform(-10,10,4),-9.8,9.8)
        t[15:27]=np.clip(t[15:27].reshape(4,3)+rng.normal(0,[5,7,5],(4,3)),.2,[63,82,61]).ravel()
        t[6:15]+=rng.normal(0,.095,9)
        v,sh,B=c.shape(t);hit=int(hits_all(B[None],c.sk)[0])
        if hit:continue
        v=v@M[:3,:3].T+M[:3,3]*1000;sd=c.sd(v);ar=np.array([c.area[g][(abs(sd[g])<2.5)&(abs((v[g]-p)@h)<3.5)].sum() for g,p,h in zip(c.pads,tar,norm)])
        score=min(ar[0],125)*.1+sum(np.minimum(ar[1:],90))*.055-3*max(0,-sd.min()-2.5)-max(0,1.2-v[:,1].min()-26)*2
        if ar[0]<15 or (ar[1:]>15).sum()<2:continue
        if score>best:best=score;item=dict(cf,parameters=t,shape=sh,area=ar,depth=-sd.min(),hit=hit,source=i,score=score)
    if best>-1e5:bank.append(item);np.savez_compressed(c.out/f'{s}-best{i}.npz',**item);print(k,s,i,round(best),item['area'].astype(int),flush=True)
 if not bank:raise RuntimeError((k,s))
if __name__=='__main__':
 with ProcessPoolExecutor(4,mp_context=mp.get_context('spawn')) as ex:list(ex.map(seek,[(k,s) for k in KEYS for s in 'LR']))
