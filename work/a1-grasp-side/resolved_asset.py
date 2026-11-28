from refit import *
def tooth():
 k='store_the_toothbrushes_part2';m,_,h,g,e,b,end,tri,T,c,u=frames(k,'tooth_paste','R');f=out/'patched/final'/k;d=np.load(f/'worker.npz');A=ArmSkin(Human(),'R',d['local'],d['world_transform']);xyz=tri.reshape(-1,3)@T[b,:3,:3].T+T[b,:3,3];points=np.unique(xyz.round(6),axis=0);centre=points.mean(0);w,Q=np.linalg.eigh(np.cov(points.T));lp=(points-centre)@Q;lo,hi=lp[:,2].min(),lp[:,2].max();profile=[]
 for a in np.arange(0,1,.1):
    p=lp[((lp[:,2]-lo)/(hi-lo)>=a)&((lp[:,2]-lo)/(hi-lo)<a+.1)];profile.append(np.ptp(p[:,:2],0).round(4).tolist() if len(p) else [])
 tt=T@np.linalg.inv(T[b]);scene=o3.t.geometry.RaycastingScene(nthreads=2);scene.add_triangles(np.ascontiguousarray(xyz,'f'),np.arange(len(xyz),dtype='uint32').reshape(-1,3));ax=[];groups=np.flatnonzero(np.isin(A.dom,A.js[4:]))
 for ix in np.array_split(np.arange(b,end),16):
    p,_=A.vertices(ix);X=(p.cpu().numpy()[:,groups]-tt[ix,None,:3,3])@tt[ix,:3,:3];r=scene.compute_closest_points(o3.core.Tensor(np.ascontiguousarray(X,'f')),nthreads=2)['points'].numpy();near=np.linalg.norm(r-X,axis=2)<.0035
    ax.extend([float(np.median(((p[ids]-centre)@Q[:,2]-lo)/(hi-lo))) for p,ids in zip(r,near) if ids.any()])
 bindings=read(Path(m['original'])/'asset-selection.json')['bindings']
 res=dict(right_prim='tooth_paste',right_asset=bindings['tooth_paste'],left_prim='tooth_brush',left_asset=bindings['tooth_brush'],longitudinal_profile_m=profile,contact_axis_fraction_p05_p50_p95=np.quantile(ax,[.05,.5,.95]).tolist())
 write(f/'asset-grip.json',res);print(res)
if __name__=='__main__':tooth()
