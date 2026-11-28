"""Use registered object vertices to distinguish an offscreen contact surface from a hand-position error."""
from fit_surface import *
import inspect,textwrap
env=dict(Geometry.get.__globals__);code=textwrap.dedent(inspect.getsource(Geometry.get));code=code[:code.index('o3.t.geometry.RaycastingScene')];code=code[:code.rfind('scene')]+'return verts,T\n';exec(code,env)
def core(row):
 k=row['key'];view=row['recorded_view'];m=row['config']['views'][view]['input'];cam=np.load(run/'a1-camera-release/published'/k/view/'extrinsics.npz');TC=cam['T_camera_cv_from_world'];K=cam['K_fx_fy_cx_cy'];G=Geometry(run,dict(m,key=k));out=[]
 for j,e in enumerate(row['config']['interaction_windows']):
    a=e.get('start',e.get('begin'));b=e.get('end',e.get('end_exclusive'));ids=np.arange(a,b);P,T=env['get'](G,e)
    if P is None:tri,T=T;P=tri.reshape(-1,3)
    pts=np.unique(P,axis=0);report=[]
    for f in ids:
        mat=TC[f]@T[f];p=pts@mat[:3,:3].T+mat[:3,3];p=p[p[:,2]>.001]
        if not len(p):report.append(1);continue
        uv=p[:,:2]/p[:,2,None]*K[f,:2]+K[f,2:];mi=uv.min(0);ma=uv.max(0)
        report.append(bool(ma[0]<0 or ma[1]<0 or mi[0]>=640 or mi[1]>=360))
    out.append(dict(event=j,frames=[a,b-1],entire_mesh_outside_bounds=runs(np.asarray(report,dtype=bool),ids,1)))
 return out
keys=read(run/'a1-contact-refit-v11/keys.json')
res={}
for row in rows:
 if row['key'] in keys:
    try:res[row['key']]=core(row)
    except Exception as exc:res[row['key']]={'reason':str(exc)}
(root/'object-framing.json').write_text(json.dumps(res));print('registered projections',len(res),flush=True)
