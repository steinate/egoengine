"""Fit a bounded native Worker hand to the two sides of the actual kettle handle."""
from sequence_contact import *
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
sys.path.append(str(here.parent/'a1-conveyor-grip'))
from geometry import pad_geometry

class Kettle:
    def __init__(self, side):
        self.key = 'pour_water_'+side+'_arm'
        self.p = dest/self.key
        self.out = dest/'kettle-wrap'/self.key
        self.out.mkdir(parents=True,exist_ok=True)
        self.z = dict(np.load(self.p/'worker.npz'))
        self.row = read(self.p/'task.json')
        self.ev = self.row['events'][0]
        self.a,self.b = self.ev['start'],self.ev['end_exclusive']
        self.s = side[0].upper()
        self.sk = skins[self.s]
        self.ids = finger_bones(self.s)
        self.w = jids(self.s)[2]
        self.fs=sources(self.row)
        transform=self.fs[0].T
        self.O = transform@np.linalg.inv(transform[self.a])
        self.template=dict(np.load(A/'a1-ordered-pour'/self.key/'worker.npz'))
        reg=dest/'kettle-inputs'
        self.feature=dict(np.load(reg/'a1-pour-grip'/self.key/'feature.npz'))
        self.feature.update(dict(np.load(reg/'a1-handle-wrap'/self.key/'native.npz')))
        F=self.feature
        pts=F['anchors']*1000
        levels=F['z']*1000
        self.center=np.r_[pts.mean(axis=(0,1)),levels.mean()]
        # The object origin is not necessarily at the centre of the vessel. Determine the body side from the occupied voxels.
        z=(levels.mean()*.001-F['lo'][2])/(F['hi'][2]-F['lo'][2])*(len(F['grid'])-1)
        iy,ix=np.where(F['grid'][round(z)]<0)
        xy=F['lo'][:2]+np.c_[ix/(F['grid'].shape[2]-1),iy/(F['grid'].shape[1]-1)]*(F['hi']-F['lo'])[:2]
        self.inward=unit((np.median(xy,axis=0)*1000-self.center[:2])[None])[0]
        self.palm,pads,self.area=pad_geometry(rig,self.sk,A/'a1-slender-grip/a1-slender-grip'/('skin-'+self.s+'.npz'),self.s)
        self.groups=[self.palm,*pads]
        points=np.dstack([pts,np.broadcast_to(levels[:,None],pts.shape[:2])])
        self.points=points.reshape(-1,3)
        tangent=np.roll(points,-1,axis=1)-np.roll(points,1,axis=1)
        normals=unit(np.stack([tangent[:,:,1],-tangent[:,:,0]],axis=2))
        self.normals=normals.reshape(-1,2)
        self.tree=cKDTree(self.points)
        self.scale=(np.array(F['grid'].T.shape)-1)/((F['hi']-F['lo'])*1000)
    def gap(self,xyz):
        F=self.feature;q=(xyz-F['lo']*1000)*self.scale;c=q.clip(0,np.array(F['grid'].T.shape)-1)
        return map_coordinates(F['grid'].T,c.T,order=1,mode='nearest')*1000+np.linalg.norm((q-c)/self.scale,axis=1)
    def local_mm(self,g,i):
        O=self.O[i]
        return (self.sk.points(g)-O[:3,3]*1000)@O[:3,:3]
    def stat(self,v):
        d,ind=self.tree.query(v)
        n=self.normals[ind]@self.inward
        side=(n<-.15)
        s=(d<=2.5)
        inner=[g[s[g]&(n[g]>.15)] for g in self.groups[2:]]
        palm=self.palm[s[self.palm]&side[self.palm]]
        return [self.area[palm].sum(),sum(self.area[idx].sum() for idx in inner),sum(len(idx)>=3 for idx in inner),int(s[self.groups[1]].sum()>=3),np.maximum(0,-self.gap(v).min())]
    def fit(self):
        a=self.a;sk=self.sk;ids=self.ids;s=self.s;T=self.O[a];w=self.w;z=self.template
        g=fk(z['local'][a:a+1],parents,z['world_transform'])[0]
        ori=np.linalg.inv(T)@g[w];v0=self.local_mm(g,a);seed=z['local'][a].astype(float)
        d,ind=self.tree.query(v0);n=self.normals[ind]@self.inward
        selected=[]
        for j,grp in enumerate(self.groups):
            side_pen=np.maximum(0,n[grp]+.22) if j==0 else np.maximum(0,.22-n[grp]) if j>=2 else 0.
            rank=grp[np.argsort(d[grp]+side_pen*24)]
            # Distribute contact sites over the skin, including the palm, instead of counting one nearest vertex.
            use=[rank[0]]
            for i in rank[1:]:
                if np.linalg.norm(v0[use]-v0[i],axis=1).min()>2.3:use.append(i)
                if len(use)>=(11 if j==0 else 5):break
            selected.extend(use)
        sel=np.array(selected);target=self.points[ind[sel]]
        axes=self.normals[ind[sel]];normals=np.c_[axes,np.zeros(len(axes))]
        lower=np.r_[[-30]*3,[-.65]*3,[-1.5]*9,[0]*12,[-9.94]*4]
        upper=np.r_[[30]*3,[.65]*3,[1.5]*9,np.stack((angular['MCP_max'],[85]*4,[65]*4),1).ravel()-.1,[9.94]*4]
        th=ids[0];long=ids[1:];rot0=tr(rest[th,:3,:3])@seed[th,:3,:3]
        theta=np.clip(np.r_[np.zeros(6),matrot(rot0).ravel(),angles(seed[None],rest,names,s).ravel(),np.zeros(4)],lower+1e-6,upper-1e-6)
        chains=[[np.flatnonzero(sk.coeff[:,np.where(sk.bones==b)[0][0],3]>.67) for b in bones] for bones in ids]
        station=np.linalg.inv(g[w])@g
        # Sample a patch of the outer wall for the palm and the inner wall for each curled finger.
        targets=[]
        for j,grp in enumerate(self.groups):
            allowed=np.ones(len(self.points),bool) if j==1 else ((self.normals@self.inward)<-.22 if j==0 else (self.normals@self.inward)>.22)
            tree=cKDTree(self.points[allowed])
            gaps,near=tree.query(v0[grp]);chosen=grp[np.argsort(gaps)[:8]]
            anchor=self.points[allowed][near[np.argsort(gaps)[:8]]].mean(0)
            if j>=2:anchor[2]=self.center[2]+([18,6,-6,-18][j-2])*np.sign(v0[self.groups[2],2].mean()-v0[self.groups[-1],2].mean())
            ids0=tree.query(anchor)[1];targets.append(self.points[allowed][ids0])
        def pose(t):
            rel=seed.copy();rel[th,:3,:3]=rest[th,:3,:3]@mats(clipped(t[6:15].reshape(3,3),np.deg2rad([67.8,54.8,64.8])[:,None]))
            Q=axisrot([0,0,1 if s=='R' else -1],np.deg2rad(t[15:27].reshape(4,3)));Q[:,0]=axisrot([1,0,0],np.deg2rad(t[27:]))@Q[:,0];rel[long,:3,:3]=rest[long,:3,:3]@Q
            bone=station.copy();bone[w]=np.eye(4)
            for b in ids.ravel():bone[b]=bone[parents[b]]@rel[b]
            M=ori.copy();M[:3,:3]=mats(t[3:6])@ori[:3,:3];M[:3,3]+=t[:3]*.001
            v=sk.points(bone)@M[:3,:3].T+M[:3,3]*1000
            return v,M,rel[ids,:3,:3]
        def cost(t):
            v,_,_=pose(t);sd=self.gap(v);err=v[sel]-target
            ctr=np.array([[v[grp].mean(0) for grp in ch] for ch in chains]);sections=np.concatenate([ctr,(ctr[:,:-1]+ctr[:,1:])/2],axis=1)
            sep=np.array([max(0,14.8-cdist(c1,c2).min()) for j,c1 in enumerate(sections) for c2 in sections[j+1:]])
            foot=[]
            for j,(grp,anchor) in enumerate(zip(self.groups,targets)):
                n=9 if j==0 else 5;vec=v[grp]-anchor;near=np.argsort(np.linalg.norm(vec,axis=1))[:n]
                weight=3 if j==0 else 1.8
                foot.extend((vec[near].mean(0)*weight).tolist())
                foot.extend((sd[grp[near]]*weight).tolist())
            return np.r_[foot,(err*normals).sum(1)*.65,(err*np.array([.13,.13,.38])).ravel(),sd[sel]*.35,np.minimum(0,sd+.35)*5,np.sort(np.minimum(0,sd+.6))[:8]*9,sep*4,t[:3]*.03,t[3:6]*1.1,(t[6:15]-theta[6:15])*.55,np.diff(t[15:27].reshape(4,3),axis=0).ravel()*.03]
        step=np.r_[np.full(3,.04),np.full(12,.0005),np.full(16,.025)]
        def jac(t):
            r=cost(t)
            return np.column_stack([(cost(t+v)-r)/h for v,h in zip(np.diag(step),step)])
        variant=int(os.environ.get('KETTLE_SEED','0'))
        if variant:
            rng=np.random.default_rng(110+variant)
            theta[15:27]=np.array([35,78,51]*4)+rng.normal(0,6,12)
            theta[3:6]+=rng.normal(0,.18,3);theta[27:]=rng.uniform(-6,6,4)
            theta=np.clip(theta,lower+1e-5,upper-1e-5)
        best=least_squares(cost,theta,jac=jac,bounds=(lower,upper),max_nfev=95,x_scale='jac',ftol=2e-6)
        v,M,shape=pose(best.x)
        print(s,'template',self.stat(v0),'fit',self.stat(v),flush=True)
        np.savez(self.out/('fit-'+str(variant)+'.npz'),M=M,shape=shape,parameters=best.x,indices=sel,targets=target)
if __name__=='__main__':
    Kettle(sys.argv[1]).fit()
