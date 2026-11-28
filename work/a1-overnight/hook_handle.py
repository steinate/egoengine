"""Put the index/middle pads under the handle's upper arc and the thumb across its outer surface."""
from qualification import *
from parts import surface_samples,audit_part
from whole_scene import inspect
from paired_probe import prepare
from support_test import run_one
from pathlib import Path
V='overnight_hook'
def upper_bridge(tri,m):
    m=m.copy();rad=m['radial'];up=m['up'];side=unit(np.cross(up,rad));h=m['opening_radius_m'];r0=m['gate_r'];z0=m['gate_z'];cloud,n=surface_samples(tri,145000)
    r=cloud@rad;z=cloud@up;band=(r>r0-.04*h)&(z>z0+.10*h)&(z<z0+1.95*h);near=cloud[band]
    if len(near)<50:raise ValueError('upper handle arc unavailable')
    cross0=np.median(near@side);rawtree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3))
    def cast(point,direction):
        ray=np.r_[point,direction][None];hit=rawtree.cast_rays(tensor(ray),nthreads=1);dist=hit['t_hit'].numpy()[0]
        if not np.isfinite(dist):return None
        normal=hit['primitive_normals'].numpy()[0].astype(float);normal*=np.sign(normal@(-direction)) or 1
        return point+dist*direction,normal
    opts=[]
    for ratio in (.05,.22,.42,.61,.76):
        for lateral in (-.0025,0.,.0025):
            entry=(r0+ratio*h)*rad+z0*up+(cross0+lateral)*side;in0=cast(entry,up)
            if not in0 or in0[1]@up>-.36:continue
            ix,ni=in0
            if ix@up>z0+2.1*h:continue
            back=cast(ix+.045*up+.003*rad,-up)
            if not back or back[1]@up<.4:continue
            thumb,nt=back
            if not (.002<np.linalg.norm(thumb-ix)<.028):continue
            mid=cast(entry+.35*h*rad,unit(up+.23*rad))
            if not mid:continue
            mp,nm=mid
            sep=np.linalg.norm(mp-ix)
            if sep<.004 or sep>.024:continue
            opts.append((4*max(0,.55+ni@up)+abs(sep-.012)*24+.18*ratio,[thumb,ix,mp],[nt,ni,nm]))
    if not opts:raise ValueError('no reachable two-sided upper bridge on this cup')
    _,p,n=min(opts,key=lambda z:z[0]);m.update(points=np.asarray(p),normals=np.asarray(n),half_z=max(m['half_z'],max(abs(np.asarray(p)@up-z0))+.003))
    return m
def task(k):
    from handle_ik import fit_grip
    parent='overnight_exterior' if worker_path(k,'overnight_exterior').exists() else plan[k]['variant'];src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();e=specs[k]['windows'][0]
    rec=fit_grip(k,0,e,x,z,fk(x,prior['parents'],z['world_transform']),hook=True)
    out=folder/V/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x));(out/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),ik_sha256=sha(HERE/'handle_ik.py'),events=[rec])))
    evaluate(k,V);assess((V,k));audit_part((k,V));inspect(k,V);run_one((k,V));prepare(k,V);print(k,summarize(k,V)['geometry_reasons'],flush=True)
if __name__=='__main__':
    for k in ['hang_the_cup_on_rack_left_arm','hang_the_cup_on_rack_right_arm']:
        try:task(k)
        except Exception:(HERE/(k+'.hook-error')).write_text(traceback.format_exc())
