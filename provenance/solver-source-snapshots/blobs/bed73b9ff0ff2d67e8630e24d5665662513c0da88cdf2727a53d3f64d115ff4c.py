"""Approach each cube over the top, close around its sides, then follow it until release."""
from cube_grip import *
from kettle_motion import bake
class Stack(Cube):
    def approach_path(self,x,g,grip):
        f=np.arange(len(x));a,b=self.a,self.b;w=self.w
        blend=ease((f-a+88)/55)*ease((b+79-f)/51)
        O=self.O[f.clip(0,b-1)];ids=self.ids
        opened=dict(np.load(self.out/(self.s+'-open.npz')))
        close=ease((f-a+26)/18)*ease((b+13-f)/14)
        M=O@grip['M'];pre=O@opened['M']
        target=pre[:,:3,3]+(M[:,:3,3]-pre[:,:3,3])*close[:,None]
        target[:,2]+=.085*(1-ease((f-a+54)/30))+.074*ease((f-b-8)/28)
        ori=qslerp(pre[:,:3,:3],M[:,:3,:3],close[:,None])
        pos=g[:,w,:3,3]+(target-g[:,w,:3,3])*blend[:,None];rot=qslerp(g[:,w,:3,:3],ori,blend[:,None])
        near=qslerp(np.broadcast_to(opened['shape'],(len(f),*grip['shape'].shape)),grip['shape'],close[:,None,None,None])
        return pos,rot,blend,qslerp(x[:,ids,:3,:3],near,blend[:,None,None,None])
def solve(k):
    c=Stack(k,'L');x=c.z['local'].copy();W=c.z['world_transform']
    for s in 'LR':
        c=Stack(k,s);c.z['local']=x
        cfg=dict(np.load(c.out/(s+'-grip.npz')));x=bake(c,cfg)
    x=x.astype(c.z['local'].dtype);np.savez_compressed(c.out/'worker.npz',**dict(c.z,local=x));G=fk(x,parents,W)
    for s in 'LR':
        c=Stack(k,s);q,bad=limits(x,G,s);cross=np.flatnonzero(hits_all(G,c.sk));pos=whole_skin(G,c.sk);ii=np.arange(c.a,c.b);sd=c.field.query(pos[ii],ii)
        print(k,s,'bad',int(bad.sum()),[(k,q[k]) for k in q if q[k]['frames']][:5],'cross',len(cross),cross[:10],'depth',round(-sd.min()*1000,1),'rates',[(names[j],round(peakrot(x[:,j,:3,:3]),1)) for j in jids(s)],'motion',motion(G,x)[s],flush=True)
if __name__=='__main__':solve(sys.argv[1])
