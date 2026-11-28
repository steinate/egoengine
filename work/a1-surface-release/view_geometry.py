"""Check uncropped projected target area at every source frame for the unmodified cameras."""
from fit_surface import *
from scipy.spatial import ConvexHull
r=next(r for r in rows if r['key']=='heat_the_food_in_the_microwave');m=r['config']['views'][r['recorded_view']]['input'];st=Usd.Stage.Open(m['stage']);p=st.GetPrimAtPath('/World/Food/Aligned');points=np.unique(triangles(p).reshape(-1,3),axis=0);points=points[ConvexHull(points).vertices]
def clip(ps,axis,sign,threshold):
    q=[]
    for a,b in zip(ps,np.roll(ps,-1,axis=0)):
        i=sign*(a[axis]-threshold)>=0;j=sign*(b[axis]-threshold)>=0
        if i:q.append(a)
        if i!=j:q.append(a+(b-a)*(threshold-a[axis])/(b[axis]-a[axis]))
    return np.array(q)
def area(p):return abs(np.sum(p[:,0]*np.roll(p[:,1],1)-p[:,1]*np.roll(p[:,0],1)))*.5 if len(p)>2 else 0
d={}
for view in (r['recorded_view'],'front'):
    c=np.load(run/'a1-camera-release/published'/r['key']/view/'extrinsics.npz');TT=c['T_camera_cv_from_world'];KK=c['K_fx_fy_cx_cy'];out=[]
    for i in range(m['frames']):
        t=TT[i]@np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(i)).T
        q=points@t[:3,:3].T+t[:3,3];uv=q[:,:2]/q[:,2:]*KK[i,:2]+KK[i,2:];h=uv[ConvexHull(uv).vertices];poly=h
        for a,b,v in [(0,1,0),(0,-1,640),(1,1,0),(1,-1,360)]:
            if len(poly):poly=clip(poly,a,b,v)
        out.append([round(area(poly),2),round(area(h),2),np.round(h.mean(0),1).tolist()])
    d[view]=out
print({v:{i:x[i] for i in [110,116,130,141,145,165,185,215,245]} for v,x in d.items()})
(root/'food-visibility.json').write_text(json.dumps(d))
