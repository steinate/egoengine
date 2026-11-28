"""Small anatomical MCP adjustments to seat exterior finger patches on the pouring feature."""
from fit_surface import *
from arms import turn
from audit import DIGITS

def solve(k):
    row=next(r for r in rows if r['key']==k);m=row['config']['views'][row['recorded_view']]['input']
    src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';cfg=read(src.with_name('config.json'));e,=cfg['interaction_windows'];side=e['side'];a,b=e['start'],e['end_exclusive']
    z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);n=len(x);option=read(root/'options.json')
    asset=run/'a1-hoi-quality'/k/'objects'/e['object'];T=np.load(asset/'field.npz')['T'];tri=np.load(asset/'tri.npz')['tri'];mesh=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
    F=np.load(run/'a1-pour-grip'/k/'feature.npz');sk=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side)
    ids=np.concatenate(sk.tip);split=np.cumsum([len(i) for i in sk.tip])[:-1];saved={}
    for _ in range(option.get('passes',2)):
        g=fk(x,prior['parents'],z['world_transform']);path=np.zeros((n,5,3))
        for f in range(a,b):
            p=sk.points(g[f])[ids]*.001
            v=(p-T[f,:3,3])@T[f,:3,:3];res=mesh.compute_closest_points(tensor(v),nthreads=1);cp=res['points'].numpy()
            up=cp@T[a,:3,:3].T+T[a,:3,3];ii=np.searchsorted(F['z'],up[:,2]).clip(0,len(F['z'])-1)
            dxy=up[:,:2]-F['centers'][ii];rad=unit(dxy);surface_gap=(dxy@F['dirs'].T-F['profile'][ii]).max(1)
            normal=res['primitive_normals'].numpy()@T[a,:3,:3].T
            eligible=(abs(surface_gap)<.0028)&(up[:,2]>=F['z0'])&(up[:,2]<=F['z1'])&(abs((normal[:,:2]*rad).sum(1))>.45)
            contact_world=cp@T[f,:3,:3].T+T[f,:3,3];gap=np.linalg.norm(p-contact_world,axis=1)
            outward=np.c_[rad,np.zeros(len(rad))]@T[a,:3,:3]@T[f,:3,:3].T
            for d,gr in enumerate(np.split(np.arange(len(ids)),split)):
                if d not in option.get("digits",range(5)):continue
                valid=gr[eligible[gr]]
                if len(valid)<6:continue
                selected=valid[np.argsort(gap[valid])[:10]]
                if len(selected)<6:continue
                j=names.index(side+'_'+DIGITS[d]+'1');pivot=g[f,j,:3,3];point=p[selected].mean(0);target=contact_world[selected].mean(0)+outward[selected].mean(0)*option['target_mm']*.001
                excess=max(0,float(np.quantile(gap[selected],.7))-.0017)
                if not excess:continue
                offset=(target-point);offset*=min(1.,option.get('max_mm',3)*.001/max(np.linalg.norm(offset),1e-8))
                v0=point-pivot;v1=v0+offset;Q=turn(v0[None],v1[None])[0];B=g[f,j,:3,:3];path[f,d]=Rotation.from_matrix(B.T@Q@B).as_rotvec()
        fr=np.arange(n);weight=np.clip((fr-a+20)/20,0,1)*np.clip((b+20-fr)/20,0,1)
        if 'repair_frames' in option:
            centers=np.asarray(option['repair_frames'])
            weight*=np.exp(-.5*((fr[:,None]-centers)/option.get('width',5))**2).max(1)
        path[:a]=path[a];path[b:]=path[b-1];path=gaussian_filter1d(path,option['sigma'],axis=0,mode='nearest')*weight[:,None,None]
        for d,name in enumerate(DIGITS):
            j=names.index(side+'_'+name+'1');x[:,j,:3,:3]=x[:,j,:3,:3]@Rotation.from_rotvec(path[:,d]).as_matrix()
        saved['mcp_delta_'+str(_)]=path
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],[*cfg['refit']['contact_solver'],dict(pad_seating=option,parent_sha256=sha(src))],saved)
for k in jobs:solve(k)
