"""Convert simulated particle density into a compact animated surface in the recorded world frame."""
import os,json,sys,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent;run=here.parent
sys.path[:0]=[str(run/'runtime41/extscache/omni.warp.core-1.2.1'),str(run/'runtime41/exts/omni.isaac.ml_archive/pip_prebundle'),str(run/'runtime41/exts/omni.isaac.core_archive/pip_prebundle')]
import numpy as np
from scipy.ndimage import gaussian_filter
import warp as wp
wp.init()
def bake(key):
    dst=here/key/os.environ.get('A1_LIQUID_DIR','liquid');r=json.loads((dst/'receipt.json').read_bytes());src=dst/'track.npz'
    points=np.load(src)['points'];n,p,_=points.shape
    config=r['cfg'];spacing=float(config.get('particleContactOffset',.005)*config.get('spacing_scale',1.2))
    step=max(.0027,spacing*.9);zfloor=float(np.quantile(points[0,:,2],.001)-.012)
    vertices=[];indices=[];vhead=[0];ihead=[0];bounds=[]
    # Fixed-density radius and threshold across the episode avoid pulsing surfaces.
    for cloud in points:
        keep=(cloud[:,2]>zfloor-.035)&(np.linalg.norm(cloud[:,:2]-points[0,:,:2].mean(0),axis=1)<1.35)
        p0=cloud[keep];vv=np.empty((0,3));ix=np.empty(0,np.int32)
        if len(p0)>6:
            origin=np.floor(p0.min(0)/step)*step-3*step
            coords=(p0-origin)/step;dims=(np.ceil(coords.max(0)).astype(int)+5).tolist()
            grid=np.zeros(dims,np.float32);base=np.floor(coords).astype(int);frac=coords-base
            for a in (0,1):
                for b in (0,1):
                    for c in (0,1):
                        bits=np.array([a,b,c]);w=np.prod(np.where(bits,frac,1-frac),axis=1)
                        np.add.at(grid,tuple((base+bits).T),w)
            grid=gaussian_filter(grid,.92);iso=wp.MarchingCubes(*dims,max_verts=200000,max_tris=300000,device='cuda')
            iso.surface(wp.array(grid,dtype=wp.float32,device='cuda'),threshold=.085)
            vv=iso.verts.numpy()*step+origin;ix=iso.indices.numpy().reshape(-1).astype(np.int32)
        vertices.append(vv.astype('f'));indices.append(ix);vhead.append(vhead[-1]+len(vv));ihead.append(ihead[-1]+len(ix));bounds.append(int(keep.sum()))
    assert np.median(np.diff(vhead))>50 and len(vhead)==r['frames']+1
    # Quantize positions to one tenth of a millimetre; indices are local to their frame.
    origin=points[0].mean(0);coords=np.rint((np.concatenate(vertices)-origin)*10000).astype(np.int32)
    np.savez_compressed(dst/'surface.npz',vertices=coords,origin=origin,faces=np.concatenate(indices),vhead=vhead,ihead=ihead)
    receipt=dict(r,visible_particles_range=[min(bounds),max(bounds)],vertices_per_frame=[int(np.min(np.diff(vhead))),int(np.max(np.diff(vhead)))],grid_step_m=step,geometry_sha256=hashlib.sha256((dst/'surface.npz').read_bytes()).hexdigest(),particle_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    # Evaluate receiving-volume occupancy where the exact actor track is available.
    fields=run/'a1-hoi-quality'/key/'objects'
    stats={}
    for pfield in fields.glob('*/field.npz'):
        F=np.load(pfield);T=F['T'];loc=(points-T[:,None,:3,3])@T[:,:3,:3]
        lo=F['lo'];hi=F['hi'];center=(hi+lo)/2;half=(hi-lo)*.40
        count=np.all(np.abs(loc-center)<half,axis=2).sum(1);stats[pfield.parent.name]=dict(start=int(count[0]),end=int(count[-1]),peak=int(count.max()))
    receipt['inner_box_occupancy']=stats
    (dst/'surface.json').write_text(json.dumps(receipt));print(key,stats,flush=True)
if __name__=='__main__':bake(sys.argv[1])
