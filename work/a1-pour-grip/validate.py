"""Independent comparison of actual skinned fingers against the moving CAD feature."""
from feature import inputs,model
from refit import *
from quality import table_distance
from opposition import supported,opposed
def validate(k,version):
    name,s,(m,d,h,g,event,b,end,tri,T,_,u)=inputs(k);F=model(k,tri,T,b);dst=out/('pour-'+version)/'final'/k;dst.mkdir(parents=True,exist_ok=True);path=src/'final'/k/'worker.npz' if version=='before' else dst/'worker.npz'
    d=np.load(path);A=ArmSkin(Human(),s,d['local'],d['world_transform']);J=A.js;groups=[np.flatnonzero(np.isin(A.dom,J[4+j*3:7+j*3])) for j in range(5)]
    xyz=tri@T[b,:3,:3].T+T[b,:3,3];zc=F['center'];rad=.029 if name=='pot' else .028
    # This is the original CAD, including the actual contours and tessellation.
    use=(xyz[:,:,2].max(1)>F['z0']-.009)&(xyz[:,:,2].min(1)<F['z1']+.009)&(np.linalg.norm(xyz[:,:,:2]-zc[:2],axis=2).min(1)<rad)
    mesh=xyz[use];scene=o3.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(np.ascontiguousarray(mesh.reshape(-1,3),'f'),np.arange(mesh.size//3,dtype='uint32').reshape(-1,3))
    ts=T@np.linalg.inv(T[b]);tt=tensor(ts);grid=(tensor(F['grid'])[None,None],tensor(F['lo']),tensor(F['hi']),tt)
    phases=np.arange(len(ts));floorfit=read(Path(m['layout'])/'fit.json');ok=[];multi=[];depth=[];ground=[];closest=[];zheld=[];wpath=[]
    for ix in np.array_split(phases,max(1,len(phases)//32)):
        p,g=A.vertices(ix);wpath.extend(((g[:,A.ids[J[3]],:3,3]-tt[ix,:3,3])[:,None]@tt[ix,:3,:3])[:,0].cpu().numpy());sd=sdf(p,(grid[0],grid[1],grid[2],tt[ix])).cpu().numpy();depth.extend(-sd.min(1)*1000);ground.extend(table_distance(p,floorfit).amin(1).cpu().numpy()*1000)
        loc=((p-tt[ix,None,:3,3])@tt[ix,:3,:3]).cpu().numpy();qry=scene.compute_closest_points(o3.core.Tensor(np.ascontiguousarray(loc,'f')),nthreads=2);cp=qry['points'].numpy();nr=qry['primitive_normals'].numpy();gap=np.linalg.norm(loc-cp,axis=2)
        for j,i in enumerate(ix):
            zz=cp[j,:,2];a=F['z'];cen=np.stack([np.interp(zz,a,F['centers'][:,x]) for x in [0,1]],1);radvec=cp[j,:,:2]-cen
            # Discard the inner wall of hollow vessels and horizontal ledges.
            unit=radvec/np.maximum(np.linalg.norm(radvec,axis=1)[:,None],1e-7)
            support=radvec@F['dirs'].T;rows=np.clip(np.searchsorted(a,zz),0,len(a)-1)
            exterior=(support-F['profile'][rows]).max(1)>-.0024
            outward=np.sum(nr[j,:,:2]*unit,axis=1);nn=nr[j].copy();nn[outward<0]*=-1
            mask=exterior&(zz>=F['z0'])&(zz<=F['z1'])&(abs(outward)>.46)
            dist=np.where(mask,gap[j],1);closest.append(float(dist.min()*1000))
            near=(dist<.0035)&(sd[j]>-.0032);regions=[supported(cp[j,gr[near[gr]]],nn[gr[near[gr]]],.016) for gr in groups]
            count=sum(opposed([regions[0],z]) for z in regions[1:]);ok.append(count>=1);multi.append(count)
            zheld.append(float(np.median(zz[near])) if near.any() else np.nan)
    ok=np.asarray(ok);multi=np.asarray(multi);depth=np.maximum(0,depth);ground=np.asarray(ground);sl=slice(b,end);zheld=np.asarray(zheld);present=np.flatnonzero(ok[:end]);turn=np.rad2deg(Rotation.from_matrix(ts[:,:3,:3]).magnitude());tilt=next((int(i) for i in range(b,end) if turn[i]>3),b)
    res=dict(frames=len(ts),begin=b,end=end,hold=end-b,first_contact=int(present[0]) if len(present) else None,first_tilt=tilt,opposed=int(ok[sl].sum()),two_fingers=int((multi[sl]>=2).sum()),at_start=bool(ok[b]),at_motion=bool(ok[event.get('motion_onset',b)]),at_tilt=bool(ok[tilt]),peak_inside_mm=round(float(max(depth)),2),hold_peak_mm=round(float(max(depth[sl])),2),table_mm=round(float(min(ground)),2),gap_p95_mm=round(float(np.percentile(closest[b:end],95)),2),contact_height_span_mm=round(float(np.ptp(np.nanquantile(zheld[sl],[.05,.95]))*1000),2) if np.isfinite(zheld[sl]).any() else None)
    write(dst/'feature-check.json',res);np.savez_compressed(dst/'feature-frames.npz',opposed=ok,multi=multi,depth=depth,table=ground,nearest=closest,height=zheld,wrist=wpath);print(k,version,res,flush=True)
if __name__=='__main__':validate(*sys.argv[2:4])
