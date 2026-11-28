"""Inspect the actual rendered door frame separately from glazing, in a hinge-aligned metric basis."""
from fit_surface import *
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
k='open_the_microwave_left_arm_part1'
r=next(row for row in rows if row['key']==k);m=r['config']['views']['tasks']['input'];e=r['config']['interaction_windows'][0];a,b=e['start'],e['end_exclusive'];geo=Geometry(run,dict(m,key=k));sc,inv=surface(geo,e);T=np.linalg.inv(inv);rel=inv[0]@T
angles=np.rad2deg(Rotation.from_matrix(rel[:,:3,:3]).magnitude());M=rel[angles.argmax()];axis=unit(Rotation.from_matrix(M[:3,:3]).as_rotvec())
hinge=np.linalg.lstsq(np.vstack([np.eye(3)-M[:3,:3],axis]),np.r_[M[:3,3],0.],rcond=None)[0]
st=Usd.Stage.Open(m['stage']);p=st.GetPrimAtPath('/World/Mechanism/instance/contact_link')
def localmesh(q):
    U=inv[0]@np.asarray(UsdGeom.Xformable(q).ComputeLocalToWorldTransform(0)).T
    return triangles(q)@U[:3,:3].T+U[:3,3]
points=[];labels=[]
for q in Usd.PrimRange(p,Usd.TraverseInstanceProxies()):
    if q.IsA(UsdGeom.Mesh) and 'collis' not in str(q.GetPath()):
        arr=localmesh(q);points.extend(arr);labels.extend([q.GetName()]*len(arr))
tri=np.array(points);n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);N=unit(n[np.argmax(np.linalg.norm(n,axis=1))]);right=unit(np.cross(axis,N));right*=np.sign((tri.mean((0,1))-hinge)@right);up=unit(np.cross(N,right));up*=np.sign(up@np.array([0,0,1]))
A=np.stack((right,N,up));local=(tri-hinge)@A.T
print('hinge degree samples',[(i,round(float(angles[i]),3)) for i in [0,87,140,175,200,220,225,230,235,241]], 'first >.2 deg',np.flatnonzero(angles>.2)[:5])
for label in set(labels):
    V,I=np.unique(local[np.array(labels)==label].reshape(-1,3).round(6),axis=0,return_inverse=True);I=I.reshape(-1,3);E,C=np.unique(np.sort(np.concatenate([I[:,[0,1]],I[:,[0,2]],I[:,[1,2]]],axis=0),axis=1),axis=0,return_counts=True)
    comps,ix=connected_components(coo_matrix((np.ones(len(E)),E.T),shape=(len(V),len(V))),directed=False)
    print(label,'intervals mm',np.round(np.array([V.min(0),V.max(0)])*1000,2),'unique coords', [np.unique(np.round(V[:,c]*1000,1)).tolist() for c in range(3)],'components',comps,'edge counts',np.unique(C,return_counts=True))
    for c in range(comps):print('part',c,len(V[ix==c]),np.round(np.array([V[ix==c].min(0),V[ix==c].max(0)])*1000,2))
np.savez(root/'authored-frame.npz',triangles_m=tri,mesh_names=np.array(labels),basis=A,hinge=hinge,target_to_world=T,angle_degrees=angles)
