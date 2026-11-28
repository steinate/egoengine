"""Find low-acceleration grasp offsets on the original trajectory with exact segment/mesh collision checks."""
from fit_surface import *
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
def solve_case(r):
    k=r['key'];version=read(root/'keys.json')[k];base=run/'a1-grasp-audit-1126';d=run/version if version!='baseline' else base
    v=r['recorded_view'];m=r['config']['views'][v]['input'];source=Path(m['worker']) if d==base else d/'smooth'/k/'worker.npz'
    cfg=read((d if d!=base else run/'a1-contact-refit')/'smooth'/k/'config.json');data=dict(np.load(source));x=data['local'].copy();g=fk(x,prior['parents'],data['world_transform']);geo=Geometry(run,dict(m,key=k))
    events=read(d/'result'/(k+'.json'))['events'];corn=tables[k].get('corners');table=(ConvexHull(np.asarray(corn)[:,:2]).equations,np.median(np.asarray(corn)[:,2])) if corn else None
    house=shell_geometry(m) if r['cat']=='关节机构操作' else None;hp=d/'housing'/(k+'.json');hs=read(hp)['events'] if hp.exists() else [{}]*len(events)
    records=[];saves={};N=len(x);t=np.arange(N)
    for side in 'LR':
        wr=names.index(side+'_Hand');sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side);si,pads=sample_skin(sk);si2=si[::5]
        faces=np.load(run/'a1-slender-grip'/('skin-'+side+'.npz'))['tri'];edges=np.unique(np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]),axis=1),axis=0)
        shift=np.zeros((N,3))
        for j,(e,ev) in enumerate(zip(r['config']['interaction_windows'],events)):
            rs=ev['penetr']+hs[j].get('ranges',[])
            if ev['side']!=side or not rs or 'vertex' in e:continue
            sc,inv=surface(geo,e)
            if sc is None:continue
            T=np.linalg.inv(inv);samples=np.unique(np.r_[np.linspace(ev['b'],ev['end']-1,6).astype(int),[p for a,b in rs for p in (a,(a+b)//2,b)]])
            if len(samples)>20:samples=samples[np.linspace(0,len(samples)-1,20).astype(int)]
            f=samples[len(samples)//2];w=(inv[f]@g[f,wr])[:3,3];near=sc.compute_closest_points(tensor(w[None]),nthreads=1)['points'].numpy()[0];direction=unit(w-near)
            dirs=unit(np.array([[a,b,c] for a in [-1.,0.,1.] for b in [-1.,0.,1.] for c in [-1.,0.,1.] if (a,b,c)!=(0,0,0)]+[direction.tolist(),(-direction).tolist()]))
            offsets=np.vstack([[0,0,0],(dirs[:,None]*np.array([.003,.006,.010,.015,.022,.032,.045])[None,:,None]).reshape(-1,3)])
            loss=np.zeros(len(offsets));geom=[]
            for f in samples:
                pts=sk.points(g[f])*.001;pp=pts@inv[f,:3,:3].T+inv[f,:3,3];geom.append((int(f),pp,pts))
                q=pp[si][None]+offsets[:,None];dist=sc.compute_distance(tensor(q),nthreads=1).numpy()*1000
                tip=np.stack([dist[:,ix].min(1) for ix in pads],axis=1);two=np.sort(tip,axis=1)[:,1]
                loss+=7*(two-3).clip(0)**2+12*(dist.min(1)-1.5).clip(0)**2
                if table:
                    poly,z=table;a=pts[si2][None]+(offsets@T[f,:3,:3].T)[:,None]
                    inside=(a[:,:,:2]@poly[:,:2].T+poly[:,2]).max(2)<0;loss+=16*np.maximum(0,np.where(inside,(z-a[:,:,2])*1000,0).max(1)-1)**2
            loss=loss/len(samples)+.014*np.linalg.norm(offsets*1000,axis=1)**2
            # Retain directions even where a side of a concave or double-walled target gives misleading near-surface distances.
            shortlist=np.unique(np.r_[np.argsort(loss)[:36],1+np.arange(len(dirs))*7+np.argmin(loss[1:].reshape(-1,7),axis=1),0])
            exact=[];bestcost=np.inf
            for i in shortlist[np.argsort(loss[shortlist])]:
                score=loss[i];target_cross=shell_cross=0
                for f,pp,pts in geom:
                    p=pp+offsets[i];hit=raycross(sc,p,edges);target_cross+=int(hit>=3);score+=min(hit,90)*.7+55*int(hit>=3)
                    if house:
                        ht=house[1][f];hw=(pts+T[f,:3,:3]@offsets[i])@ht[:3,:3].T+ht[:3,3]
                        if house[0].compute_distance(tensor(hw[si2]),nthreads=1).numpy().min()<.016:
                            hh=raycross(house[0],hw,edges);shell_cross+=int(hh>=4);score+=min(hh,90)*1.1+70*int(hh>=4)
                    if score>bestcost:break
                if score<bestcost:bestcost=score;best_i=i;counts=(target_cross,shell_cross)
            anchor=offsets[best_i];a=max(0,min(ev['b'],min(u for u,z in rs))-3);end=max(ev['end'],max(z for u,z in rs)+1)
            weight=np.clip((t-a+25)/25,0,1)*np.clip((end+25-t)/25,0,1);weight=weight**2*(3-2*weight)
            shift+=(T[:,:3,:3]@anchor)*weight[:,None]
            records.append(dict(side=side,object=ev['obj'],offset_m=anchor.tolist(),engage=a,release=end,sample_crossings=counts,cost=float(bestcost)))
        sm=gaussian_filter1d(shift,2.2,axis=0,mode='nearest');reach(x,g,side,sm,g[:,wr,:3,:3]);saves[side]=sm
    write_task(r,source,cfg,data,x,np.load(m['worker'])['local'],records,saves)
if __name__=='__main__':
    for k in jobs:solve_case(next(r for r in rows if r['key']==k))
