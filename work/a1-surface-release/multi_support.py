"""Choose a contact patch with simultaneous directed clearance of a rigid target, its casing, and the tabletop."""
from support import *
def plan(row):
    k=row['key'];v=row['recorded_view'];m=row['config']['views'][v]['input'];version=read(root/'keys.json')[k];base=run/'a1-grasp-audit-1126';d=run/version if version!='baseline' else base
    src=Path(m['worker']) if d==base else d/'smooth'/k/'worker.npz';z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);geom=Geometry(run,dict(m,key=k));cfg=read((d if d!=base else run/'a1-contact-refit')/'smooth'/k/'config.json')
    evs=read(d/'result'/(k+'.json'))['events'];hp=d/'housing'/(k+'.json');hs=read(hp)['events'] if hp.exists() else [{}]*len(evs)
    shell=shell_geometry(m) if hp.exists() else None;corn=tables[k].get('corners');table=(ConvexHull(np.asarray(corn)[:,:2]).equations,np.median(np.asarray(corn)[:,2])) if corn else None;tt=read(d/'tablemesh'/(k+'.json'))
    N=len(x);rec=[];save={}
    for s in 'LR':
        wr=names.index(s+'_Hand');sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);ids,pads=sample_skin(sk);si=ids[::3];pd=[np.flatnonzero(np.isin(si,t)) for t in sk.tip];off=np.zeros((N,3))
        for ei,(ev,event) in enumerate(zip(evs,row['config']['interaction_windows'])):
            if ev['side']!=s or 'vertex' in event:continue
            a,b=ev['b'],ev['end'];rs=ev['penetr']+hs[ei].get('ranges',[])+[ss for ss in tt.get(s,[]) if ss[0]<b and ss[1]>=a-25]
            if not rs:continue
            sc,inv=surface(geom,event)
            if sc is None:continue
            T=np.linalg.inv(inv);low=max(0,min(ss[0] for ss in rs)-6);high=min(N,max(ss[1] for ss in rs)+7)
            samples=np.unique(np.r_[np.linspace(low,high-1,8).astype(int),[(u+v)//2 for u,v in rs]])
            directions=unit(np.array([[a,b,c] for a in [-1,0,1] for b in [-1,0,1] for c in [-1,0,1] if (a,b,c)!=(0,0,0)]))
            seed=[];tangents=[]
            for U in directions:
                side=unit(np.cross(U,np.eye(3)[np.argmin(abs(U))]));vertical=np.cross(U,side)
                for lateral in [np.zeros(3),side,-side,vertical,-vertical]:
                    for radius in ([0] if not lateral.any() else [.013,.03]):
                        seed.append(U);tangents.append(lateral*radius)
            u=np.asarray(seed);sl=np.asarray(tangents);cost=np.zeros(len(u))
            def gaps(f,pts,uu,tan,skids):
                M=inv[f];pt=pts[skids]@M[:3,:3].T+M[:3,3];p=pt[None]+tan[:,None]
                U=np.broadcast_to(uu[:,None],p.shape);org=p+.46*U
                def cast(scene,pos,direc):
                    rays=tensor(np.concatenate([pos,-direc],axis=2));h=scene.cast_rays(rays,nthreads=1)['t_hit'].numpy()
                    return (.46-h).max(1)
                obj=cast(sc,org,U);amount=np.where(np.isfinite(obj),obj,0);world_u=uu@T[f,:3,:3].T
                if shell:
                    mat=shell[1][f]@T[f];inside=cast(shell[0],org@mat[:3,:3].T+mat[:3,3],U@mat[:3,:3].T);amount=np.maximum(amount,inside)
                if table:
                    eq,top=table;ww=(p+amount[:,None,None]*U)@T[f,:3,:3].T+T[f,:3,3]
                    take=(ww[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2)<0;bury=np.maximum(0,np.where(take,top-ww[:,:,2],0).max(1))
                    amount+=np.where(world_u[:,2]>.15,bury/np.maximum(.15,world_u[:,2]),0)
                amount=np.clip(amount+.0007,-.060,.090)
                return p+amount[:,None,None]*U,amount,~np.isfinite(obj)
            for f in samples:
                wp=sk.points(g[f])*.001;pos,dist,miss=gaps(f,wp,u,sl,si);ds=sc.compute_distance(tensor(pos),nthreads=1).numpy()*1000
                tips=np.stack([ds[:,ix].min(1) for ix in pd],axis=1);two=np.sort(tips,axis=1)[:,1]
                cost+=12*(two-2).clip(0)**2+25*(ds.min(1)-.7).clip(0)**2+60*miss+.042*(1000*dist)**2+.022*np.linalg.norm(sl*1000,axis=1)**2
                if table:
                    eq,top=table;ww=pos@T[f,:3,:3].T+T[f,:3,3];inside=(ww[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2)<0
                    cost+=25*np.maximum(0,1000*np.where(inside,top-ww[:,:,2],0).max(1)-.6)**2
            j=cost.argmin();U=u[j:j+1];S=sl[j:j+1];fr=np.arange(max(0,low-26),min(N,high+26));dist=[]
            for f in fr:
                _,t,_=gaps(f,sk.points(g[f])*.001,U,S,np.arange(len(sk.coef)));dist.append(t[0])
            dist=np.array(dist);soft=gaussian_filter1d(dist,4.5,mode='nearest');soft=gaussian_filter1d(np.maximum(soft,dist-.001),1.5,mode='nearest')
            w=np.clip((fr-low+26)/26,0,1)*np.clip((high+26-fr)/26,0,1);w=w*w*(3-2*w)
            vec=U*soft[:,None]+S;off[fr]+=np.einsum('fij,fj->fi',T[fr,:3,:3],vec)*w[:,None]
            rec.append(dict(side=s,target=ev['obj'],frame_range=[low,high],outward=U.tolist(),tangent_m=S.tolist(),max_shift_m=float(np.linalg.norm(vec,axis=1).max())))
        reach(x,g,s,off,g[:,wr,:3,:3]);save[s]=off
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],rec,save)
if __name__=='__main__':
    for key in jobs:plan(next(r for r in rows if r['key']==key))
