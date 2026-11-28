(root/'tablemesh').mkdir(exist_ok=True)
for row in rows:
 k=row['key'];ranges0=read(root/'table'/(k+'.json'));out={}
 if any(ranges0.values()):
    try:
        c=row['config'];m=c['views'][row['recorded_view']]['input'];st=Usd.Stage.Open(m['stage'])
        src=tables[k]['source'];options=[src] if src.startswith('/') else ['/World/Table','/World/table','/World/Tabletop','/World/Worktop','/World/Support']
        p=next((st.GetPrimAtPath(x) for x in options if st.GetPrimAtPath(x)),None)
        if not p:raise ValueError('没有独立的桌面显示网格')
        xf=UsdGeom.Xformable(p);T=np.asarray(xf.ComputeLocalToWorldTransform(0)).T;v=triangles(p).reshape(-1,3)@T[:3,:3].T+T[:3,3];sc=objtree(v,np.arange(len(v)).reshape(-1,3))
        z=np.load(m['worker']);g=fk(z['local'],prior['parents'],z['world_transform'])
        for s,spans in ranges0.items():
            P=run/'a1-slender-grip'/('skin-'+s+'.npz');sk=Skin(P,prior,s);tri=np.load(P)['tri'];ed=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
            mask=np.zeros(len(g),bool)
            for l,u in spans:
                for f in range(l,u+1):
                    v=sk.points(g[f])*.001;mask[f]=raycross(sc,v,ed)>=3
            out[s]=runs(mask,np.arange(len(g)),4)
    except Exception as ex:out['error']=repr(ex)
 (root/'tablemesh'/(k+'.json')).write_text(json.dumps(out))
os._exit(0)
