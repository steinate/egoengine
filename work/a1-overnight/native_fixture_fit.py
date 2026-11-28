"""Fit to the rendered material and to the contact field of Isaac's native convex decomposition."""
from mesh_refit_queue import *
from paired_probe import prepare
from scipy.spatial import ConvexHull
VNEW='overnight_native_fixture'
def make_field(parts):
    from torch.nn.functional import grid_sample
    vertices=np.concatenate(parts)*1000;lower=vertices.min(0)-22.;upper=vertices.max(0)+22.;shape=np.ceil((upper-lower)/1.45).astype(int)+1;step=(upper-lower)/(shape-1);field=np.full(shape,22.,dtype='f4')
    for v in parts:
        v=v*1000;planes=ConvexHull(v).equations
        lo=np.maximum(0,np.floor((v.min(0)-22.-lower)/step).astype(int));hi=np.minimum(shape,np.ceil((v.max(0)+22.-lower)/step).astype(int)+1)
        si=tuple(slice(l,h) for l,h in zip(lo,hi));xx=np.meshgrid(*[np.arange(l,h)*m+o for l,h,m,o in zip(lo,hi,step,lower)],indexing='ij');coords=np.stack(xx,-1).reshape(-1,3)
        dist=np.concatenate([(sub@planes[:,:3].T+planes[:,3]).max(1) for sub in np.array_split(coords,max(1,len(coords)//2500))])
        np.minimum(field[si],dist.reshape(field[si].shape),out=field[si])
    F=ten(field.transpose(2,1,0).copy())[None,None];A=ten(lower);U=ten(upper-lower)
    def distance(x):
        sample=2*(x-A)/U-1;v=grid_sample(F,sample[None,None],mode='bilinear',padding_mode='border',align_corners=True)
        return v[0,0,0]
    return distance
def fit(k):
    vlist={'insert_the_markpen_in_penholder_left_arm':'overnight_polish','insert_the_flower_in_vase_right_arm':'overnight_rollout_fine','hang_the_cup_on_rack_left_arm':'overnight_material'}
    parent=vlist.get(k,'overnight_load');src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();e=specs[k]['windows'][0];g=fk(x,prior['parents'],z['world_transform'])
    tri,T=extract(k,0);name=e['object'];hulls=np.load(HERE/'native_hulls'/k/'world.npz');parts=[(hulls[h]-T[0,:3,3])@T[0,:3,:3] for h in hulls if h.startswith(name+'_')];assert parts
    distance=make_field(parts);setup0=setup(k,0,z,e);grade,history=setup0 if setup0 else (None,[])
    recipe=fit_grip(k,0,e,x,z,g,transport=True,force_balance=True,pad_preload=True,native_field=distance,table_floor=float(np.median(np.asarray(tables[k]['corners'])[:,2])),candidate_grade=grade)
    d=folder/VNEW/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),native_cad_sha256=sha(HERE/'native_hulls'/k/'world.npz'),hand_solver_sha256=sha(HERE/'handle_ik.py'),recipe=recipe)))
    evaluate(k,VNEW);assess((VNEW,k));audit_part((k,VNEW));run_one((k,VNEW));build(k,VNEW);prepare(k,VNEW);print('completed',k,summarize(k,VNEW)['geometry_reasons'],flush=True)
if __name__=='__main__':
    for k in sorted(plan,key=lambda k:0 if k=='insert_the_flower_in_vase_right_arm' else 1):
        if k.startswith(('insert_the_flower','hang_the_cup','insert_the_markpen')):
            try:fit(k)
            except Exception:print(k,traceback.format_exc(),flush=True)
