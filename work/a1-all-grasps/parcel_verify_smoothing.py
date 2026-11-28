"""Verify hand transport and actual skin intersections, including the approach to the parcel."""
from parcel_contact_smooth import *
from review import target_for,skins,Geometry
from gate import spans
from frame_visibility import examine
def run_check(v):
    dest=folder/v/KEY;path=dest/'worker.npz';z=dict(np.load(path));src=dict(np.load(folder/BASE/KEY/'worker.npz'))
    g=fk(z['local'],prior['parents'],z['world_transform']);g0=fk(src['local'],prior['parents'],src['world_transform'])
    sk=skins['L'];row=specs[KEY];geo=Geometry(run,dict(row['input'],key=KEY));target=target_for(geo,row['windows'][0],z)
    faces=np.load(run/'a1-slender-grip/skin-L.npz')['tri'];edges=np.unique(np.sort(faces[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
    deep=[];original=[];drift=[];start=284
    for f in range(start,len(g)):
        tree,T=target(f)
        points=sk.points(g[f])*.001;prev=sk.points(g0[f])*.001
        if f>=CONTACT:drift.append(float(np.max(np.linalg.norm(points-prev,axis=1))*1000))
        for pts,store in [(points,deep),(prev,original)]:
            loc=pts@T[:3,:3].T+T[:3,3]
            dep=0.
            if tree.compute_distance(tensor(loc),nthreads=1).numpy().min()<.014 and raycross(tree,loc,edges)>=3:
                dep=max(0.,-float(tree.compute_signed_distance(tensor(loc),nthreads=1,nsamples=3).numpy().min())*1000)
            store.append(dep)
    m=metrics(z['local'],z['world_transform'])
    res=dict(before=metrics(src['local'],src['world_transform']),after=m,hand_surface_max_change_during_grasp_mm=max(drift),before_deep_approach=spans(np.array(original[:CONTACT-start])>=4),after_deep_approach=spans(np.array(deep[:CONTACT-start])>=4),approach_window_first_frame=start,approach_peak_mm=[max(original[:CONTACT-start]),max(deep[:CONTACT-start])],hold_peak_mm=max(deep[CONTACT-start:]),visible=examine((KEY,v))[1])
    (dest/'smoothness.json').write_text(json.dumps(res));print(v,'skin delta',round(max(drift),3),'depth',res['approach_peak_mm'],res['after_deep_approach'],'hold',res['hold_peak_mm'],'deg',[(n,m[n]['contact']['step_deg'],m[n]['lift']['step_deg']) for n in m],flush=True)
if __name__=='__main__':
    for v in args:run_check(v)
