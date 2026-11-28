"""Measure rendered skin against the two exterior sides of the authored free flange, including the swing."""
from fit_surface import *
from scipy.spatial.transform import Rotation as R
for k in jobs:
    row=next(r for r in rows if r['key']==k);meta=row['config']['views']['tasks']['input']
    base=run/'a1-contact-refit-v93';mesh=np.load(base/'authored-frame.npz');A=mesh['basis'];T=mesh['target_to_world'];inv=np.linalg.inv(T);h=mesh['hinge'];tri=((mesh['triangles_m'][mesh['mesh_names']=='door_frame_8']-h)@A.T)*1000
    levels=[np.unique(tri[:,:,i].round(2)) for i in range(3)];x0,x1=levels[0][-2:];y0,y1=levels[1][-2:];top=levels[2][-1];bottom=levels[2][0]
    p=root/'smooth'/k/'worker.npz';z=np.load(p);g=fk(z['local'],prior['parents'],z['world_transform']);cfg=read(p.with_name('config.json'));e=cfg['interaction_windows'][0];sk=Skin(run/'a1-slender-grip/skin-L.npz',prior,'L');ev=[]
    sc,_=surface(Geometry(run,dict(meta,key=k)),e);front_mat=((tri[:,:,1]-y1).__abs__().max(1)<.05);back_mat=((tri[:,:,1]-y0).__abs__().max(1)<.05)
    def tree(sel):
        v=tri[sel].reshape(-1,3)*.001;return objtree(v,np.arange(len(v)).reshape(-1,3))
    front,back=tree(front_mat),tree(back_mat)
    for f in range(e['start'],e['end_exclusive']):
        P=sk.points(g[f])*.001;local=((P@inv[f,:3,:3].T+inv[f,:3,3]-h)@A.T)*1000
        report={}
        for name,S,open_side in [('front',front,local[:,1]>=y1-.05),('back',back,local[:,1]<=y0+.05)]:
            dist=S.compute_distance(tensor(local*.001),nthreads=1).numpy()*1000;near=(dist<=4)&open_side
            # The broad panel is continuous with the thin returned flange. Exclude points on the glazing or far up the panel.
            near&=(local[:,0]>x0-30)&(local[:,0]<x1+4)
            patches=[]
            for ids in sk.tip:
                sel=ids[near[ids]]
                patches.append(dict(vertices=len(sel),span_mm=round(float(np.linalg.norm(np.ptp(local[sel],axis=0))),2) if len(sel) else 0.,gap_mm=round(float(dist[sel].min()),3) if len(sel) else None))
            report[name]=patches
        valid=lambda p:p['vertices']>=3 and p['span_mm']>=1
        matched=any(valid(report[u][0]) and any(valid(q) for q in report[v][1:]) for u,v in [('back','front'),('front','back')])
        ev.append(dict(frame=f,opposed=matched,**report))
    rep=dict(worker_sha256=sha(p),frame_mesh='door_frame_8',front_triangles=int(front_mat.sum()),back_triangles=int(back_mat.sum()),thickness_mm=float(y1-y0),frame_measurements=ev)
    (root/(k+'.flange.json')).write_text(json.dumps(rep));print('opposed',sum(r['opposed'] for r in ev),'/',len(ev),[(f['frame'],[p['vertices'] for p in f['front']],[p['vertices'] for p in f['back']]) for f in [ev[0],ev[-10],ev[-1]]])
