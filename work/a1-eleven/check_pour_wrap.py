"""Independent full-frame native triangle and multi-finger contact audit."""
import sys
keys=sys.argv[1:]
from auditgeom import *
from audit import hits
from itertools import combinations
from scipy.spatial.distance import pdist

def audit(k):
    dest=root/'smooth'/k; cfg=read(dest/'config.json')
    e,=cfg['interaction_windows'];a,b=e['start'],e['end_exclusive'];side=e['side'];obj=e['object']
    asset=run/'a1-hoi-quality'/k/'objects'/obj
    T=np.load(asset/'field.npz')['T'];tri=np.load(asset/'tri.npz')['tri'];mesh=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
    skin=Skin(run/'a1-slender-grip'/('skin-'+side+'.npz'),prior,side)
    z=np.load(dest/'worker.npz');g=fk(z['local'],prior['parents'],z['world_transform'])
    Ffile=run/'a1-pour-grip'/k/'feature.npz'
    if Ffile.exists():
        F=np.load(Ffile);z0,z1=F['z0'],F['z1'];cent=F['centers'];heights=F['z'];profile=F['profile'];dirs=F['dirs']
    else:
        xyz=tri@T[a,:3,:3].T+T[a,:3,3];low,high=xyz[:,:,2].min(),xyz[:,:,2].max();z0,z1=low+(high-low)*np.array([.48,.78])
        cent=np.array([(xyz.max((0,1))[:2]+xyz.min((0,1))[:2])*.5]);heights=np.array([(z0+z1)*.5]);profile=None
    cube=np.array([[i,j,h] for i in (-1,0,1) for j in (-1,0,1) for h in (-1,0,1) if (i,j,h)!=(0,0,0)]).T
    track=[];wrist=names.index(side+'_Hand')
    for f in range(len(g)):
        p=skin.points(g[f]);v=(p*.001-T[f,:3,3])@T[f,:3,:3];zv=p@g[f,wrist,:3,:3]@cube
        ranges=[(zv[ix].min(0),zv[ix].max(0)) for ix in skin.digit];pairs=[]
        for i,j in combinations(range(5),2):
            if not np.any((ranges[i][1]<ranges[j][0])|(ranges[j][1]<ranges[i][0])) and hits(p[skin.faces[i]],p[skin.faces[j]]):pairs.append([i,j])
        base={'frame':f,'crossing_pairs':pairs}
        if a<=f<b:
            nrm=[];materials=[];gap=[]
            for ids in skin.tip:
                r=mesh.compute_closest_points(tensor(v[ids]),nthreads=1);cp=r['points'].numpy();dist=np.linalg.norm(cp-v[ids],axis=1)*1000
                upright=cp@T[a,:3,:3].T+T[a,:3,3];ii=np.searchsorted(heights,upright[:,2]).clip(0,len(cent)-1);delta=upright[:,:2]-cent[ii];radial=unit(delta);valid=(upright[:,2]>=z0)&(upright[:,2]<=z1)
                normal=r['primitive_normals'].numpy()@T[a,:3,:3].T;dot=(normal[:,:2]*radial).sum(1);valid&=abs(dot)>.45
                if profile is not None:valid&=abs((delta@dirs.T-profile[ii]).max(1))<.0028
                near=valid&(dist<=3.5);gap.append(round(float(dist[valid].min()),2) if valid.any() else None)
                if near.sum()>=3 and pdist(cp[near]).max()>.0015:
                    nrm.append(unit(np.median(radial[near],axis=0)));materials.append(cp[near].mean(0).tolist())
                else:nrm.append(None);materials.append(None)
            opposed=[j for j in range(1,5) if nrm[0] is not None and nrm[j] is not None and nrm[0]@nrm[j]<-.30]
            base.update(opposing_digits=opposed,surface_gap_mm=gap,patches_local_m=materials)
        track.append(base)
    out=dict(key=k,frames=len(g),interval=[a,b],worker_sha256=sha(dest/'worker.npz'),target_tri_sha256=sha(asset/'tri.npz'),object_field_and_track_sha256=sha(asset/'field.npz'),self_collision_frames=sum(bool(v['crossing_pairs']) for v in track),multi_support_frames=sum(len(v.get('opposing_digits',[]))>=2 for v in track),hold_frames=b-a,per_frame=track)
    (root/(k+'.contact-audit.json')).write_text(json.dumps(out,separators=(',',':')))
    print(k,{j:out[j] for j in ('self_collision_frames','multi_support_frames','hold_frames')},flush=True)
for k in keys:audit(k)
