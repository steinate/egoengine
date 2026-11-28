def casing(row):
 k=row['key'];out=[];c=row['config'];m=c['views'][row['recorded_view']]['input'];st=Usd.Stage.Open(m['stage']);base=st.GetPrimAtPath('/World/Mechanism')
 if not base:return {'error':'无独立机构根节点'}
 xf=UsdGeom.Xformable(base);T0=np.asarray(xf.ComputeLocalToWorldTransform(0)).T;chunks=[]
 for child in Usd.PrimRange(base,Usd.TraverseInstanceProxies()):
    path=str(child.GetPath()).lower()
    if not child.IsA(UsdGeom.Mesh) or 'contact_link' in path or 'collis' in path:continue
    me=UsdGeom.Mesh(child)
    if me.ComputeVisibility(0)=='invisible' or me.ComputePurpose() in ('guide','proxy'):continue
    try:v=triangles(child)
    except ValueError:continue
    T=np.asarray(UsdGeom.Xformable(child).ComputeLocalToWorldTransform(0)).T
    chunks.append(v.reshape(-1,3)@T[:3,:3].T+T[:3,3])
 if not chunks:return {'error':'未取得独立的固定外壳网格'}
 V=np.concatenate(chunks);tree=objtree(V,np.arange(len(V)).reshape(-1,3));z=np.load(m['worker']);g=fk(z['local'],prior['parents'],z['world_transform'])
 for ev in c['interaction_windows']:
    b=ev.get('start',ev.get('begin'));e=ev.get('end_exclusive',ev.get('end'));s=ev['side'][0].upper();p=run/'a1-slender-grip'/('skin-'+s+'.npz');sk=Skin(p,prior,s);tri=np.load(p)['tri'];eds=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0);hit=[];ids=np.arange(max(0,b-30),e)
    for f in ids:
        M=T0@np.linalg.inv(np.asarray(xf.ComputeLocalToWorldTransform(int(f))).T);v=(sk.points(g[f])*.001)@M[:3,:3].T+M[:3,3]
        dist=tree.compute_distance(tensor(v),nthreads=1).numpy()
        h=0
        if dist.min()<.012:
            ed=eds[np.min(dist[eds],1)<.018];h=raycross(tree,v,ed) if len(ed) else 0
        hit.append(h)
    out.append(dict(side=s,ranges=runs(np.array(hit)>=4,ids,4)))
 return {'events':out}
(root/'housing').mkdir(exist_ok=True)
for r in rows:
 if r['cat']!='关节机构操作':continue
 try:res=casing(r)
 except Exception as ex:res={'error':repr(ex)}
 (root/'housing'/(r['key']+'.json')).write_text(json.dumps(res))
os._exit(0)
