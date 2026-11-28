"""Test a fitted pinch with a passive object and force-limited native hand proxies.

This is an isolated contact test, not a full-scene physics certificate. The input
object is initialized at rest; its measured trajectory is used only as a target
for scoring and for generating hand controls, never to drive the passive body.
"""
from precision_motion import *
from free_load import physics, old_archive, ConvexHull


def trial(c, x, grip, pressure=0., control=False, diagnostic=False, controls_only=False):
    probe = next(old_archive.glob('airborne/*/'+c.key+'/0/probe.npz'))
    with np.load(probe) as source:
        pieces = {k: source[k] for k in source if k.startswith('obj_')}
    entry = read(old_archive/'asset_mass'/(c.key+'.json'))['values'][c.ev['object']]
    assert len(entry['bodies']) == 1
    mass = entry['bodies'][0]['mass_kg']
    start = max(0, c.a-35)
    # Stop before insertion needs the receiving vessel. That fixture is not part
    # of this isolated pinch test; it must be verified separately in the scene.
    z = c.O[:, 2, 3]
    peak = c.a + int(np.argmax(z[c.a:c.b]))
    end = min(c.b, peak+25)
    assert end > c.a+15
    T = c.O[start:end]
    on = c.ev.get('motion_onset', c.a)
    obj = np.concatenate(list(pieces.values()))
    geo = dict(pieces, T=T, b=np.array(max(0, on-start)), e=np.array(len(T)),
               mass=np.array(mass), table=float((obj@T[0,:3,:3].T+T[0,:3,3])[:,2].min()))
    if os.getenv('PINCH_SOFT_FINGER_TORSION_M'):
        geo['soft_finger_torsion_m']=float(os.environ['PINCH_SOFT_FINGER_TORSION_M'])
    g = fk(x[start:end], parents, c.z['world_transform'])
    sk = c.sk
    pts = whole_skin(g, sk)
    surface_normals=[]
    if os.getenv('PINCH_SURFACE_NORMALS')=='1':
        frames=np.arange(start,end)
        for ids in c.pads[:len(grip['normals'])]:
            pad=pts[:,ids];distance=c.field.query(pad,frames)
            gradient=np.stack([(c.field.query(pad+.0006*a,frames)-c.field.query(pad-.0006*a,frames))/.0012 for a in np.eye(3)],axis=-1)
            weight_pad=np.exp(-np.minimum(abs(distance)/.0015,20)**2)*c.area[ids][None]
            normal=unit((gradient*weight_pad[:,:,None]).sum(1))
            normal=unit(smooth(normal,2.,axis=0,mode='nearest'))
            surface_normals.append(normal)
    dom = sk.bones[sk.coeff[:,:,3].argmax(1)]
    direction = mv(T[:,:3,:3], grip['normals'][0])
    weight = ease((np.arange(start,end)-c.a+7)/8)
    for suffix in ['Hand', *[d+str(j) for d in DIGITS for j in (1,2,3)]]:
        name = c.s+'_'+suffix
        v = pts[:,dom==names.index(name)]
        pos = v.mean(1)
        dv = v-pos[:,None]
        ref = dv[min(c.a-start+4,len(dv)-1)]
        U, _, V = np.linalg.svd(ref.T@dv)
        U[:,:,-1] *= np.linalg.det(U@V)[:,None]
        geo['after_g_'+name] = ref[ConvexHull(ref).vertices]
        geo['after_pos_'+name] = pos + ([3,0,0] if control else 0)
        geo['after_rot_'+name] = tr(U@V)
        count=len(grip['normals']);loaded=['Thumb3','Index3','Mid3'][:count]
        if pressure and suffix in loaded:
            normal=grip['normals'][loaded.index(suffix)]
            amount=pressure if suffix=='Thumb3' else pressure/(count-1)
            # A reach solver may rotate the hand around a cylindrical shaft.
            # Follow the realized hand frame, not the old nominal object frame.
            world_normal=surface_normals[loaded.index(suffix)] if surface_normals else mv(g[:,c.w,:3,:3],grip['M'][:3,:3].T@normal)
            geo['preload_'+name] = -world_normal*(amount*weight[:,None])
    if controls_only:return geo
    contacts=[]
    def sample(model,data,frame):
        if not diagnostic:return
        measured=[]
        for i in range(data.ncon):
            con=data.contact[i];pair=[model.geom(g).name for g in (con.geom1,con.geom2)]
            if any(p.startswith('o') and p[1:].isdigit() for p in pair):
                force=np.zeros(6);physics.mj.mj_contactForce(model,data,i,force)
                measured.append(dict(pair=pair,force=force[0],distance=con.dist,point=con.pos.tolist(),dimension=int(con.dim),friction=con.friction.tolist()))
        contacts.append(dict(frame=start+frame,contacts=measured))
    r = physics.simulate(geo, mu=.65, stage='full', record=True,sample_callback=sample if diagnostic else None)
    xyz = r.pop('xyz'); rot = r.pop('rot')
    r.update(start=start, end=end, mass_kg=mass, friction=.65, pressure_N=pressure,
             preload_normal_source='measured episode surface SDF' if surface_normals else 'proposal ray normal',
             soft_finger_torsion_m=geo.get('soft_finger_torsion_m'),
             rise_from_rest_mm=float((xyz[:,2].max()-xyz[0,2])*1000),
             reference_rise_mm=float((T[:,2,3].max()-T[0,2,3])*1000),
             initialization='rest_on_support', passive_object=True,
             scope='isolated pinch acquisition and lift; receiver and scene excluded')
    if diagnostic:r['contact_trace']=contacts
    return r, dict(xyz=xyz, rot=rot, target=T, start=start)


def run(k):
    c = PinchMotion(k,0); out = dest/'affordance-review'/k
    for path in sorted(out.glob('event-0-pinch-*-motion-smooth.json')):
        info = read(path)
        if not info['passed_geometry']: continue
        x = np.load(path.with_suffix('.npz'))['local']
        grip = dict(np.load(out/info['seed']))
        records = []
        for pressure in (0.,1.,2.5):
            r, trace = trial(c,x,grip,pressure)
            records.append(r)
            print(k,path.stem,pressure,r,flush=True)
            np.savez_compressed(out/(path.stem+f'-load-{pressure}.npz'),**trace)
            if r['passed']: break
        ctrl,_ = trial(c,x,grip,0.,True)
        records.append(dict(ctrl,control='hand displaced 3m'))
        path.with_name(path.stem+'-load.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__':run(sys.argv[1])
