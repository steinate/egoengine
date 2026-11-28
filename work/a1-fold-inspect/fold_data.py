import sys,json
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom
folder=Path(__file__).resolve().parent;run=folder.parent
sys.path.insert(0,str(run/'a1-joint-replan/code'))
from joints import Rig,logrot,exp,measure
from replan import euler,axis,D
from joint_axes import evaluate
from polish import restore
from verify import windows
from scipy.ndimage import gaussian_filter1d
def setup(k):
    inp=folder/'tasks'/k
    m=json.loads((inp/'input.json').read_text());h=Rig(run);d=dict(np.load(m['worker']));g=h.fk(d['local'],d['world_transform']);z=np.load(inp/'extrinsics.npz');fit=json.loads((Path(m['layout'])/'fit.json').read_text());st=Usd.Stage.Open(fit['source']);attr=UsdGeom.Mesh(st.GetPrimAtPath('/root/model/triangles')).GetPointsAttr();events=[e for e in windows(m) if e['side'].upper().startswith('L')];patches=np.array([[np.asarray(attr.Get(int(i)+1))[e['vertex']] for e in events] for i in d['source_frame']]);return m,h,d,g,z,events,patches
def project(p,mat,K):
    c=(mat[:,:3,:3]@p[:,:,None])[:,:,0]+mat[:,:3,3];return c[:,:2]/c[:,2:]*K[:,:2]+K[:,2:]
if __name__=='__main__':
 for k in sys.argv[1:]:
    m,h,d,g,z,events,pts=setup(k);M=z['T_camera_cv_from_world'];K=z['K_fx_fy_cx_cy']
    print(k,events)
    curves=[project(p,M,K) for p in [g[:,h.idx('L_Hand'),:3,3],g[:,h.idx('L_Index3'),:3,3],pts[:,0],pts[:,1]]]
    for i in [0,60,94,300,460,510,700,790,815,870,940,980,1018,1050,1199]:print(i,[xy[i].round().tolist() for xy in curves])
