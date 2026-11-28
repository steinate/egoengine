"""Seat both opposing native hands on the raised outer lip of the tray before lifting together."""
from pressure_patches import *
from parts import surface_samples
from scipy.spatial import ConvexHull
from render_queue import render
V='overnight_bilateral_rim'
def section(tri,up,hand,middle,height,hand_right):
    V=tri.reshape(-1,3);center=(V.min(0)+V.max(0))*.5;flat=V-center-np.outer((V-center)@up,up);u,si,vt=np.linalg.svd(flat,full_matrices=False)
    rad=unit(vt[0]);rad*=np.sign((hand-center)@rad);t=unit(np.cross(up,rad));t*=np.sign(t@hand_right) or 1.
    loc=np.stack([rad,t,up],axis=1);vv=(V-center)@loc;mesh=objtree(vv,np.arange(len(vv)).reshape(-1,3));lo=vv.min(0);hi=vv.max(0);width=hi[0]-lo[0];breadth=hi[1]-lo[1]
    section=np.stack(np.meshgrid(hi[0]-np.linspace(.006,.034,19),np.linspace(lo[1]+.022,hi[1]-.022,29)),axis=-1).reshape(-1,2)
    offsets=np.array([[-.003,0.],[.001,-.014],[0,0],[.001,.014]])
    x=section[:,None,:]+offsets;start=np.broadcast_to(lo[2]-.04,x.shape[:2]).copy();start[:,0]=hi[2]+.04;dirs=np.zeros((*x.shape[:2],3));dirs[:,:,2]=1.;dirs[:,0,2]=-1.
    rays=np.concatenate([x,start[:,:,None],dirs],2);res=mesh.cast_rays(tensor(rays.reshape(-1,6)),nthreads=2);dh=res['t_hit'].numpy().reshape(x.shape[:2]);N=res['primitive_normals'].numpy().reshape(dirs.shape);N*=np.where((N*dirs).sum(2,keepdims=True)>0,-1.,1.)
    good=np.isfinite(dh).all(1)&(np.min(abs(N[:,:,2]),axis=1)>.48);P=np.dstack([x,start+dh*dirs[:,:,2]]);depth=P[:,0,2]-P[:,1:,2].mean(1);good&=(depth>.002)&(depth<.030)
    if not good.any():raise ValueError('No supporting tray section with measured top and underside')
    ids=np.flatnonzero(good);h=(P[ids]@loc.T+center)@up
    # Leave space under the raised lip for the distal pad at first contact.
    score=4.2*np.maximum(0.,height+.008-h[:,1:].min(1))+abs(depth[ids]-.012)+.29*abs(section[ids,1]-(hand-center)@t)+.19*(hi[0]-section[ids,0])
    i=ids[np.argmin(score)];return dict(points=P[i]@loc.T+center,normals=N[i]@loc.T,digits=[0,1,2,3],radial=rad,kind='tray rim',up=up,opening_radius_m=None)
def solve(k,parent,hull_fit=False):
    variant="overnight_compliant_rim" if hull_fit else V
    src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();rows=[];table=float(np.median(np.array(tables[k]['corners'])[:,2]))
    for j,e in enumerate(specs[k]['windows']):
        if e.get('object')!='place_object':continue
        a=e['start'];b=e['end_exclusive'];s=e['side'][0].upper();g=fk(x,prior['parents'],z['world_transform']);sk=skins[s];f=(a+b)//2;tri,T=extract(k,j);up=unit(T[a,2,:3]);P=(sk.points(g[f])*.001-T[f,:3,3])@T[f,:3,:3];pad=np.stack([P[ix].mean(0) for ix in sk.tip]);sep=pad[3]-pad[1]
        h=section(tri,up,pad.mean(0),None,table-T[a,2,3],sep);hulls=None
        if hull_fit:
            proxy=np.load(HERE/"airborne"/parent/k/str(j)/"probe.npz");hulls=[proxy[m] for m in proxy.files if m.startswith("obj_")]
        res=fit_grip(k,j,e,x,z,g,solid=True,transport=True,pad_preload=True,patch_override=h,table_floor=table,contact_hulls=hulls)
        rows.append(dict(event=j,side=s,normal=h['normals'].tolist(),patch_m=h['points'].tolist(),fit=res))
    d=folder/variant/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha=sha(__file__),native_solver_sha=sha(HERE/'handle_ik.py'),tray_events=rows)))
    evaluate(k,variant);assess((variant,k));run_one((k,variant));build(k,variant);print(k,summarize(k,variant)['geometry_reasons'],flush=True)
if __name__=='__main__':
    for k,v in [('stack_the_boxes_left_right','overnight_block_transfer'),('stack_the_boxes_right_left','overnight_yielding_pads')]:
        try:solve(k,v)
        except Exception:print(k,traceback.format_exc(),flush=True)
