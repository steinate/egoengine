"""Fit opposed native digit pads to the inside and outside of the measured tray sidewalls."""
from cube_arm import *
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
KEYS=['stack_the_boxes_left_right','stack_the_boxes_right_left']
class Tray(Cube):
    def __init__(self,k,s):
        super().__init__(k,s);self.out=dest/'tray-rim'/k;self.out.mkdir(parents=True,exist_ok=True);self.j=next(i for i,e in enumerate(self.row['events']) if e['object']=='place_object' and e['side']==s)
        self.ev=self.row['events'][self.j];self.a=self.ev['start'];self.b=self.ev['end_exclusive'];self.field=self.fs[self.j];self.O=self.field.T
        self.probe=next((old_archive/'airborne').glob('*/'+k+'/'+str(self.j)+'/probe.npz'));self.sign=1 if s=='R' else -1
    def fit_rim(self,i):
        x=self.z['local'];W=self.z['world_transform'];G=fk(x,parents,W);f=self.a;T=self.O[f];ori=T[:3,:3].T@G[f,self.w,:3,:3]
        t=np.zeros(31);t[6:15]=matrot(tr(rest[self.ids[0],:3,:3])@x[f,self.ids[0],:3,:3]).ravel();t[15:27]=np.tile([36,48,25],4)
        if i in [1,3,5]:ori=T[:3,:3].T@G[min(f+20,self.b-1),self.w,:3,:3]
        if i in [4,5]:ori=basis(unit(np.array([self.sign*.25,-.45,-1.])),np.array([0.,-1.,0.]))@self.native
        v0=self.shape(t)[0]@ori.T;side=self.sign;order=np.sign((v0[self.pads[-1]].mean(0)-v0[self.pads[1]].mean(0))[2]) or 1
        z0=[6,9,-6,2,5,-4][i];y0=[7,12,12,1,6,13][i];target=[];norm=np.array([[-side,0,0],*([[side,0,0]]*4)])
        for j,du in enumerate([0,-21,-7,8,21]):
            y=y0+(4 if j==0 else 0);z=z0+order*du;xs=np.linspace(130,149,100) if not j else np.linspace(150,160,100)
            pts=np.c_[xs*side,np.full(len(xs),y),np.full(len(xs),z)];target.append(pts[np.argmin(abs(self.sd(pts)))])
        target=np.array(target);base=target.mean(0)-np.array([v0[p].mean(0) for p in self.pads]).mean(0)
        # Condition hand orientation on a reachable shoulder at the beginning and end of the lift.
        u,e,w=jids(self.s);S=G[[f,self.b-1],u,:3,3];Fs=self.O[[f,self.b-1]]
        def pose(y):
            v,sh,B=self.shape(y[:31]);Q=mats(y[3:6])@ori;P=base+y[:3];return v@Q.T+P,Q,P,sh,B
        def residual(y):
            v,Q,P,sh,B=pose(y);patch=[]
            for j,(group,point,n) in enumerate(zip(self.pads,target,norm)):
                d=v[group]-point;u0=d[np.argsort((d*d).sum(1))[:5]]
                patch.extend((u0@n+.55)*(1.9 if j<3 else 1));patch.extend((u0.mean(0)-n*(u0.mean(0)@n))*.49)
            sd=self.sd(v);cent=np.array([[v[c].mean(0) for c in ch] for ch in self.chains]);cent=np.concatenate([cent,(cent[:,:-1]+cent[:,1:])/2],axis=1)
            bend,roll,flex,dev=np.deg2rad(y[31:].reshape(2,4).T);el=rest[e,:3,:3]@axisrot([1,0,0],bend)@axisrot(unit(rest[w,:3,3]),roll);wr=rest[w,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev)
            U=Fs[:,:3,:3]@Q@tr(wr)@tr(el);E=mv(Fs[:,:3,:3],P*.001)+Fs[:,:3,3]-mv(U@el,rest[w,:3,3]);Sh=E-mv(U,rest[e,:3,3])
            return np.r_[patch,3.5*np.minimum(np.sort(sd)[:18]+1.4,0),3*np.minimum(v[:,1].min()+23,0),[max(0,16-cdist(a,b).min()) for j,a in enumerate(cent) for b in cent[j+1:]],(y[6:15]-t[6:15])*.9,(y[15:27]-t[15:27])*.025,np.diff(y[15:27].reshape(4,3),axis=0).ravel()*.07,y[27:31]*.1,(Sh-S).ravel()*135,np.minimum(side*(E[:,0]-Sh[:,0]),0)*150]
        lo=np.r_[[-75]*3,[-1.6]*3,[-1.35]*9,[1]*12,[-9.5]*4,np.tile([31,-48,-29,-14],2)];hi=np.r_[[75]*3,[1.6]*3,[1.35]*9,np.tile([64,82,61],4),[9.5]*4,np.tile([127,48,29,14],2)]
        t0=np.r_[t,np.tile([84,0,0,0],2)];res=least_squares(residual,np.clip(t0,lo+.001,hi-.001),bounds=(lo,hi),x_scale='jac',diff_step=.0006,max_nfev=90,ftol=.00009)
        v,Q,P,sh,B=pose(res.x);M=np.eye(4);M[:3,:3]=Q;M[:3,3]=P*.001;sd=self.sd(v);ar=[self.area[g][(abs(sd[g])<2.5)&(abs((v[g]-p)@n)<3.5)].sum() for g,p,n in zip(self.pads,target,norm)]
        np.savez_compressed(self.out/(self.s+str(i)+'.npz'),M=M,shape=sh,parameters=res.x,area=ar,targets=target,normals=norm,hit=hits_all(B[None],self.sk)[0],depth=-sd.min(),shouldercost=res.cost)
        print(self.key,self.s,i,np.array(ar).astype(int),round(-sd.min(),1),hits_all(B[None],self.sk)[0],flush=True)
    def approach_path(self,x,g,grip):
        f=np.arange(len(x));blend=ease((f-self.a+72)/53);closed=ease((f-self.a+25)/22);H=self.O@grip['M'];p=H[:,:3,3].copy();p[:,2]+=.10*(1-ease((f-self.a+43)/38))
        sh=grip['shape'];opened=sh.copy();opened[1:]=sh[1:]@axisrot([0,0,self.sign],np.deg2rad(-np.minimum(angles_from(grip),[12,20,15])))
        near=qslerp(np.broadcast_to(opened,(len(f),*sh.shape)),sh,closed[:,None,None,None])
        return g[:,self.w,:3,3]+(p-g[:,self.w,:3,3])*blend[:,None],qslerp(g[:,self.w,:3,:3],H[:,:3,:3],blend[:,None]),blend,qslerp(x[:,self.ids,:3,:3],near,blend[:,None,None,None])
def angles_from(gr):return gr['parameters'][15:27].reshape(4,3)
def fit(job):k,s,i=job;Tray(k,s).fit_rim(i)
if __name__=='__main__':
 jobs=[(k,s,i) for i in [0,1,4,2,3,5] for k in KEYS for s in 'LR']
 with ProcessPoolExecutor(5,mp_context=mp.get_context('spawn')) as ex:list(ex.map(fit,jobs))
