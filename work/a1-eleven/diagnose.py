"""Measure the material surface actually available to the hand and the projected position of the existing grip."""
from fit_surface import *
from scipy.spatial import ConvexHull
import inspect,textwrap
env=dict(Geometry.get.__globals__);code=textwrap.dedent(inspect.getsource(Geometry.get)).split('o3.t.geometry.RaycastingScene')[0];exec(code[:code.rfind('scene')]+'return verts,T\n',env)
def diagnose(k):
 r=next(r for r in rows if r['key']==k);view=r['recorded_view'];m=r['config']['views'][view]['input'];geo=Geometry(run,dict(m,key=k))
 cam=np.load(run/'a1-camera-release/published'/k/view/'extrinsics.npz');src=run/read(root/'keys.json')[k]/'smooth'/k/'worker.npz';z=np.load(src);g=fk(z['local'],prior['parents'],z['world_transform']);out=[]
 for e in r['config']['interaction_windows']:
    a=e.get('begin',e.get('start'));b=e.get('end',e.get('end_exclusive'));s=e['side'][0].upper();sk=Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s);P,T=env['get'](geo,e)
    if P is None:P,T=T
    P=np.unique(P.reshape(-1,3),axis=0);fields=[]
    for f in range(a,b):
        C=cam['T_camera_cv_from_world'][f];K=cam['K_fx_fy_cx_cy'][f];wp=P@T[f,:3,:3].T+T[f,:3,3];hand=sk.points(g[f])*.001
        def uv(v):
            p=v@C[:3,:3].T+C[:3,3];return p[:,:2]/p[:,2:]*K[:2]+K[2:]
        obj=uv(wp);tips=uv(np.asarray([hand[i].mean(0) for i in sk.tip]));palm=uv(g[f,[names.index(s+'_Hand')],:3,3])[0]
        bounds=np.r_[obj.min(0),obj.max(0)];eye=cam['T_world_from_camera_cv'][f,:3,3];body=[round(float(np.linalg.norm(g[f,names.index(ss+'_Upperarm'),:3,3]-eye)),3) for ss in 'LR']
        fields.append([f,bounds.round(1).tolist(),tips.round(1).tolist(),palm.round(1).tolist(),body])
    out.append(fields)
 return dict(view=view,frames=r['frames'],events=out)
for k in jobs:
 try:(root/(k+'.projection.json')).write_text(json.dumps(diagnose(k)));print(k)
 except Exception:traceback.print_exc()
