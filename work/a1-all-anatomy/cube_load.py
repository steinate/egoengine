"""Release a 100-g free cube from rest on its support, actuating only compliant Worker links."""
from cube_motion import *
from free_load import physics,ConvexHull
def trial(c,x,pressure=0,control=False):
    a,b=c.a,c.b;on=c.ev['motion_onset'];start=max(0,a-int(os.getenv("CUBE_PREROLL","34")));end=b
    T=c.O[start:end];source=np.load(c.probe);frames=np.arange(start,end);sk=c.sk;g=fk(x[start:end],parents,c.z['world_transform'])
    pts=whole_skin(g,sk);dom=sk.bones[sk.coeff[:,:,3].argmax(1)];mass=read(old_archive/'asset_mass'/(c.key+'.json'))['values'][c.ev['object']]['bodies'][0]['mass_kg']
    table=float((c.obj@T[0,:3,:3].T+T[0,:3,3])[:,2].min())
    # Assess from the first measurable lift to just before the release over the tray.
    geo=dict(T=T,b=np.array(on-start),e=np.array(len(T)),mass=np.array(mass),table=table)
    geo.update({key:source[key] for key in source if key.startswith('obj_')})
    grip=np.load(c.out/(c.s+'-grip.npz'));norm=grip['normals'][0];ease_in=ease((frames-a+5)/6);direction=mv(T[:,:3,:3],norm)
    for suff in ['Hand',*[d+str(j) for d in DIGITS for j in (1,2,3)]]:
        name=c.s+'_'+suff;j=names.index(name);v=pts[:,dom==j];pos=v.mean(1);dv=v-pos[:,None];ref=dv[min(a-start+6,len(dv)-1)]
        U,_,V=np.linalg.svd(ref.T@dv);U[:,:,-1]*=np.linalg.det(U@V)[:,None]
        geo['after_g_'+name]=ref[ConvexHull(ref).vertices];geo['after_pos_'+name]=pos+(np.array([3,0,0]) if control else 0)
        geo['after_rot_'+name]=tr(U@V)
        if pressure and suff.endswith('3'):
            amount=pressure*(-1. if 'Thumb' in suff else .25)
            geo['preload_'+name]=direction*(amount*ease_in[:,None])
    if os.environ.get('CUBE_EXPORT_PROXY') and not control:
        np.savez_compressed(c.out/'cube-contact'/('load-'+c.s+'.npz'),**geo)
    r=physics.simulate(geo,mu=.65,stage='full',record=True)
    pos=r.pop('xyz');rot=r.pop('rot')
    if os.environ.get('CUBE_TRACE'):
        np.savez_compressed(c.out/(c.s+'-trace.npz'),pos=pos,T=T,rot=rot,start=start)
    acquired=int(np.argmax(pos[:,2]-pos[0,2]>.015))+start if np.max(pos[:,2]-pos[0,2])>.015 else None
    r.update(start=start,end=end,assessment_start=on,mass_kg=mass,friction=.65,preload_N=pressure,first_15mm_frame=acquired,rise_from_rest_mm=float(np.ptp(pos[:,2])*1000),reference_rise_mm=float((T[:,2,3].max()-T[0,2,3])*1000))
    return r
if __name__=='__main__':
 c=Stack(sys.argv[1],sys.argv[2]);x=np.load(c.out/'worker.npz')['local']
 for force in [0.,2.,4.]:
    r=trial(c,x,force);print(c.key,c.s,r,flush=True)
    if r['passed']:break
