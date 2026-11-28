"""Plan the approach from the exterior of the visible surface, using directed ray supports of the skinned hand."""
from fit_surface import *
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
def projected(sc,p,dirs):
    # For a fixed direction the largest support across the hand is the first point of contact.
    d=np.broadcast_to(dirs[:,None],(len(dirs),len(p),3));origin=p[None]+d*.42
    hit=sc.cast_rays(tensor(np.concatenate([origin,-d],axis=2)),nthreads=1)['t_hit'].numpy()
    values=.42-hit;return values
def refine(r):
    k=r['key'];v=r['recorded_view'];m=r['config']['views'][v]['input'];version=read(root/'keys.json')[k];base=run/'a1-grasp-audit-1126';d=base if version=='baseline' else run/version
    src=Path(m['worker']) if d==base else d/'smooth'/k/'worker.npz';data=dict(np.load(src));x=data['local'].copy();g=fk(x,prior['parents'],data['world_transform']);geo=Geometry(run,dict(m,key=k));cfg=read((d if d!=base else run/'a1-contact-refit')/'smooth'/k/'config.json')
    evs=read(d/'result'/(k+'.json'))['events'];hs=d/'housing'/(k+'.json');housing=read(hs)['events'] if hs.exists() else [{}]*len(evs);ons=read(d/'onsets'/(k+'.json'));shell=shell_geometry(m) if hs.exists() else None
    corn=tables[k].get('corners');table=(ConvexHull(np.asarray(corn)[:,:2]).equations,np.median(np.asarray(corn)[:,2])) if corn else None;rec=[];save={}
    N=len(x);time=np.arange(N)
    for side in 'LR':
        wr=names.index(side+'_Hand');sh=names.index(side+'_Upperarm');sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side);si,pads=sample_skin(sk)
        faces=np.load(run/'a1-slender-grip'/('skin-'+side+'.npz'))['tri'];ed=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
        off=np.zeros((N,3))
        for j,(e,ev) in enumerate(zip(r['config']['interaction_windows'],evs)):
            spans=ev['penetr']+housing[j].get('ranges',[])
            if not spans or ev['side']!=side or 'vertex' in e:continue
            a=max(0,min(u for u,z in spans)-6);b=min(N,max(z for u,z in spans)+7)
            start=min(ev['b'],ons[j].get('onset') or ev['b']);end=ev['end']
            sc,inv=surface(geo,e)
            if sc is None:continue
            T=np.linalg.inv(inv);probes=np.unique(np.r_[np.linspace(a,b-1,7).astype(int),[(u+z)//2 for u,z in spans]])
            dirs=unit(np.array([[aa,bb,cc] for aa in [-1,0,1] for bb in [-1,0,1] for cc in [-1,0,1] if (aa,bb,cc)!=(0,0,0)]))
            f=probes[len(probes)//2];w=(inv[f]@g[f,wr])[:3,3];pt=sc.compute_closest_points(tensor(w[None]),nthreads=1);n=pt['primitive_normals'].numpy()[0]
            dirs=np.vstack([dirs,n,-n,unit(w-pt['points'].numpy()[0])]);cost=np.zeros(len(dirs));big=np.zeros(len(dirs));old=None
            for f in probes:
                wp=sk.points(g[f])*.001;pp=wp@inv[f,:3,:3].T+inv[f,:3,3];sp=projected(sc,pp[si],dirs)
                mx=sp.max(1);none=~np.isfinite(mx);mx[none]=0
                if f<start:mx=mx.clip(0)
                mx+=.0004;poses=pp[si][None]+dirs[:,None]*mx[:,None,None]
                ds=sc.compute_distance(tensor(poses),nthreads=1).numpy()*1000;pd=np.stack([ds[:,ix].min(1) for ix in pads],axis=1);two=np.sort(pd,axis=1)[:,1]
                big=np.maximum(big,np.abs(mx))
                cost+=.07*(mx*1000)**2+20*none+3*(two-2).clip(0)**2+4*(ds.min(1)-1.5).clip(0)**2
                if old is not None:cost+=.06*((mx-old)*1000)**2
                old=mx
                if table:
                    eq,z=table;ww=poses@T[f,:3,:3].T+T[f,:3,3];active=(ww[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2)<0
                    cost+=7*np.maximum(0,np.where(active,(z-ww[:,:,2])*1000,0).max(1)-1)**2
                if shell:
                    mt=shell[1][f]@T[f]
                    for c in np.argsort(cost)[:9]:
                        pts=(pp+dirs[c]*mx[c])@mt[:3,:3].T+mt[:3,3]
                        if shell[0].compute_distance(tensor(pts[si[::4]]),nthreads=1).numpy().min()<.014:cost[c]+=16*min(100,raycross(shell[0],pts,ed))
            choice=np.argmin(cost/len(probes)+6*np.maximum(0,big*1000-60)**2);u=dirs[choice]
            # Use every skin vertex on every corrected frame. Endpoints outside the intervention retain the source approach.
            span=np.arange(max(0,a-18),min(N,b+18));abs_off=[]
            for f in span:
                wp=sk.points(g[f])*.001;pp=wp@inv[f,:3,:3].T+inv[f,:3,3]
                length=projected(sc,pp,u[None]).max();length=length+.0006 if np.isfinite(length) else 0.
                if f<start-3:length=max(0,length)
                abs_off.append(np.clip(length,-.05,.085))
            dist=np.asarray(abs_off);sm=gaussian_filter1d(dist,2.8,mode='nearest');sm=gaussian_filter1d(np.maximum(sm,dist-.0012),1.3,mode='nearest')
            w=np.clip((span-a+18)/18,0,1)*np.clip((b+18-span)/18,0,1);w=w*w*(3-2*w)
            off[span]+=(T[span,:3,:3]@u)*(sm*w)[:,None];rec.append(dict(object=ev['obj'],side=side,start=a,end=b,direction=u.tolist(),max_offset_m=float(max(abs(sm)))))
        reach(x,g,side,off,g[:,wr,:3,:3]);save[side]=off
    write_task(r,src,cfg,data,x,np.load(m['worker'])['local'],rec,save)
if __name__=='__main__':
    for k in jobs:refine(next(r for r in rows if r['key']==k))
