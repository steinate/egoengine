from fit_surface import *
r=next(r for r in rows if r['key']=='heat_the_food_in_the_microwave');m=r['config']['views']['tasks']['input'];st=Usd.Stage.Open(m['stage']);p=st.GetPrimAtPath('/World/Food/Aligned')
food=triangles(p).reshape(-1,3);sc,h=shell_geometry(m);ff=np.arange(len(food)).reshape(-1,3);ed=np.concatenate([ff[:,[0,1]],ff[:,[1,2]],ff[:,[2,0]]]);pk=np.unique(food,axis=0)
for f in [110,165,194,207,211,215,220,225,230,240,250,262,280]:
 t=h[f]@np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(f)).T;q=food@t[:3,:3].T+t[:3,3];hits=raycross(sc,q,ed);du=sc.compute_distance(tensor(q),nthreads=1).numpy()
 print(f,q.min(0).round(3),q.max(0).round(3),hits,round(du.min()*1000,2),flush=True)
print("geometry")
for a in Usd.PrimRange(st.GetPrimAtPath('/World/Mechanism'),Usd.TraverseInstanceProxies()):
 if not a.IsA(UsdGeom.Mesh) or 'collis' in str(a.GetPath()).lower():continue
 v=np.asarray(UsdGeom.Mesh(a).GetPointsAttr().Get(0));t=np.asarray(UsdGeom.Xformable(a).ComputeLocalToWorldTransform(0)).T;q=v@t[:3,:3].T+t[:3,3];print(str(a.GetPath()).split('/visuals/')[-1],q.min(0).round(2),q.max(0).round(2))
