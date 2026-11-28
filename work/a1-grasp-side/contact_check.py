"""Independent dense native-skin checks on the metric CAD surface during grip."""
from targets import *
from opposition import supported,opposed
sys.path.insert(0,str(run/'a1-hoi-quality'))
from quality import ArmSkin,Human
def check(k,name,side,version):
    m,old,h,G,e,b,end,tri,T,c,u=frames(k,name,side);dr=out/version/'final'/k;model=Human()
    if name=='decanter':
        from check_vessel import check as glass
        glass(model,k,dr.parent);return
    xyz=tri@T[b,:3,:3].T+T[b,:3,3];obj=T@np.linalg.inv(T[b]);scene=o3.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(np.ascontiguousarray(xyz.reshape(-1,3),'f'),np.arange(xyz.size//3,dtype='uint32').reshape(-1,3))
    from scene_contacts import field
    from scipy.interpolate import RegularGridInterpolator
    grid,lo,hi=field(xyz,out/(k+'-'+name+'-metric.npz'))
    interp=RegularGridInterpolator(tuple(np.linspace(a,z,n) for a,z,n in zip(lo,hi,grid.shape[::-1])),grid.transpose(2,1,0),bounds_error=False,fill_value=1)
    results={}
    for label,path in [('before',src/'final'/k/'worker.npz'),('after',dr/'worker.npz')]:
        d=np.load(path);A=ArmSkin(model,side,d['local'],d['world_transform']);J=A.js;groups=[np.flatnonzero(np.isin(A.dom,J[4+3*i:7+3*i])) for i in range(5)]
        opp=[];regional=[];skin=[];thumb=[]
        for ii in np.array_split(np.arange(max(0,b-20),end),25):
            v,_=A.vertices(ii);M=np.linalg.inv(obj[ii]);p=v.cpu().numpy()@M[:,:3,:3].transpose(0,2,1)+M[:,None,:3,3];query=scene.compute_closest_points(o3.core.Tensor(np.ascontiguousarray(p,'f')),nthreads=2);cp=query['points'].numpy();norm=query['primitive_normals'].numpy();sd=interp(p);gap=np.linalg.norm(p-cp,axis=2)
            for i,t in enumerate(ii):
                skin.append(float(-sd[i].min()*1000))
                if t<b:continue
                pts=[];normals=[];regions=[]
                for gr in groups:
                    ix=gr[(gap[i,gr]<.004)&(sd[i,gr]>-.0035)]
                    if len(ix)<3:pts.append(None);normals.append(None);regions.append([]);continue
                    actual=ix[gap[i,ix]<.0035];zz=cp[i,actual];nr=norm[i,actual].copy();nr[(nr*(zz-c)).sum(1)<0]*=-1;regions.append(supported(zz,nr,.015))
                    cut=ix[np.argsort(gap[i,ix])[:10]];z=cp[i,cut];n=norm[i,cut].copy();n[np.sum(n*(z-c),axis=1)<0]*=-1;pts.append(z.mean(0));normals.append(n.mean(0))
                regional.append(opposed(regions));thumb.append(pts[0] is not None);opp.append(pts[0] is not None and any(p1 is not None and np.linalg.norm(p1-pts[0])>.009 and n1@normals[0]<-.25 for p1,n1 in zip(pts[1:],normals[1:])))
        np.savez_compressed(dr/('native-contacts-'+label+'.npz'),opposed=opp,patch_opposed=regional,thumb=thumb,depth=skin,start=b,end=end)
        results[label]=dict(hold=end-b,opposed=sum(opp),patch_opposed=sum(regional),thumb=sum(thumb),peak_mm=round(max(0,max(skin)),2),p95_mm=round(max(0,np.percentile(skin,95)),2))
    write(dr/'skin-check.json',results);print(k,results)
if __name__=='__main__':check(*sys.argv[2:6])
