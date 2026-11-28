import sys
requested=[a for a in sys.argv[1:] if a.startswith('pour_water')]
"""Measure opposing contact on the native CAD and solve a frictional wrench balance per hold frame."""
from bake import *
from handle import surface,unit
from scipy.optimize import linprog
def evaluate(k):
    c=context(k);dst=folder/v/k
    if v=='original_wrap':
        dst=here/k/'original';dst.mkdir(parents=True,exist_ok=True);cfg=dict(start=c['b'],end_exclusive=c['ev']['end_exclusive']);motion=Path(specs[k]['input']['worker'])
    else:cfg=read(dst/'config.json');motion=dst/'worker.npz'
    z=np.load(motion);g=fk(z['local'],prior['parents'],z['world_transform']);sk=c['sk'];O=c['O'];F=c['F'];b=cfg['start'];e=cfg['end_exclusive'];T=c['T']
    tri=np.load(c['d']/'tri.npz')['tri'];tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));groups=c['groups']+c['mid'];ids=np.unique(np.concatenate(groups));sub=[np.searchsorted(ids,x) for x in groups];area=c['area'][ids]
    # Approximate the loaded jug's centre of mass using the vessel bounds, holding it fixed in vessel coordinates.
    up=tri.reshape(-1,3)[::7]@T[b,:3,:3].T+T[b,:3,3];centre=(up.min(0)+up.max(0))/2;theta=np.arange(8)*np.pi/4;records=[]
    for f in range(b,e):
        q=(sk.points(g[f])[ids]*.001-T[f,:3,3])@T[f,:3,:3];res=tree.compute_closest_points(tensor(q),nthreads=1);cp=res['points'].numpy();dist=np.linalg.norm(q-cp,axis=1)*1000;p=cp@T[b,:3,:3].T+T[b,:3,3];raw,band,rad=surface(p*1000,F)
        nn=res['primitive_normals'].numpy()@T[b,:3,:3].T;dots=(nn[:,:2]*rad).sum(1);nn[dots<0]*=-1
        keep=band&(abs(raw)<2.5)&(dist<=2.5)&(abs(dots)>.55);inner=rad@c['inward'];patch=[];wrenches=[];group_ids=[]
        for j,idx in enumerate(sub):
            use=idx[keep[idx]]
            if j==0:use=use[inner[use]<-.15]
            elif 2<=j<=5:use=use[inner[use]>.15]
            patch.append(float(area[use].sum()) if len(use)>=3 else 0)
            if len(use)<3:continue
            nearest=use[np.argmin(dist[use])];p1=use[np.linalg.norm(p[use]-p[nearest],axis=1).argmax()]
            p2=use[np.linalg.norm(np.cross(p[use]-p[nearest],p[p1]-p[nearest]),axis=1).argmax()]
            for site in np.unique([nearest,p1,p2]):
                normal=-unit(nn[site]);point=p[site];a=unit(np.cross(normal,[0,0,1]));h=np.cross(normal,a);rays=normal+.6*(np.cos(theta)[:,None]*a+np.sin(theta)[:,None]*h)
                wrenches.extend(np.column_stack([rays,np.cross(point-centre,rays)/.05]));group_ids.extend([j]*8)
        # Friction coefficient 0.6; combined per-finger budget includes middle phalanx plus tip.
        normal_budget=[18,15,10,10,8,6];part=np.array([x if x<6 else x-4 for x in group_ids]);w=np.array(wrenches)
        load=0.
        if len(w):
            A=np.vstack([(part==i)*1. for i in range(6)]);gravity=O[f,:3,:3].T@np.array([0,0,9.81]);E=np.column_stack([w.T,-np.r_[gravity,[0.,0,0]]])
            sol=linprog(np.r_[np.zeros(len(w)),-1],A_ub=np.column_stack([A,np.zeros(6)]),b_ub=normal_budget,A_eq=E,b_eq=np.zeros(6),bounds=(0,None),method='highs')
            if sol.success:load=sol.x[-1]
        records.append([f,*patch,load])
    m=np.array(records);out=dict(worker_sha256=sha(motion),cad_sha256=sha(c['d']/'tri.npz'),frames=e-b,near_mm=2.5,outer_palm_median_mm2=round(float(np.median(m[:,1])),2),inner_digit_median_count=float(np.median((m[:,3:7]>0).sum(1))),opposed_frames=int(((m[:,1]>0)&(m[:,2]>0)&((m[:,3:7]>0).sum(1)>=3)).sum()),gravity_load_025kg_frames=int((m[:,-1]>=.25).sum()),min_capacity_kg=round(float(m[:,-1].min()),3),coeff_friction=.6,assumed_center_at_acquisition_m=centre.tolist(),normal_force_caps_N=normal_budget)
    np.savez_compressed(dst/'surface_load.npz',rows=m);(dst/'support.json').write_text(json.dumps(out));print(k,out,flush=True)
if __name__=='__main__':
    for k in requested:evaluate(k)
