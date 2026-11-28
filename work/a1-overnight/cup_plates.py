"""Export both matching saucers at their actual rigid poses for the free-cup placement test."""
from cup_table_fit import *
from cup_collision_surface import surface_parts
def save():
    k=K;root=HERE/'cup_collision'/k;stage=Usd.Stage.Open(specs[k]['input']['stage']);out={};meta={}
    for label in ['pink','purple']:
        target=next(p for p in stage.Traverse() if p.GetName()=='obj_plate_'+label)
        xf=UsdGeom.Xformable(target)
        poses=np.stack([np.array(xf.ComputeLocalToWorldTransform(f)).T for f in range(plan[k]['frames'])])
        assert np.max(abs(poses-poses[0]))<5e-5,'Plate moves and needs to be modeled as a dynamic fixture'
        tri=triangles(target);world=tri@poses[0,:3,:3].T+poses[0,:3,3]
        offset=world.mean((0,1));parts,report=surface_parts(world-offset,.001)
        for i,p in enumerate(parts):out[label+'_'+str(i)]=p+offset
        meta[label]=dict(prim=str(target.GetPath()),faces=len(tri),centroid=offset.tolist(),bound=world.reshape(-1,3).min(0).tolist(),parts=report)
    np.savez_compressed(root/'saucers.npz',**out);(root/'saucers.json').write_text(json.dumps(meta));print('saucers',len(out),flush=True)
