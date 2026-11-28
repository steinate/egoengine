"""Attribute a load spike to a CAD piece, named phalanx, time, and actual collider penetration."""
from airborne_inertia import *
import mujoco as mj
def diagnose(path):
    meta=json.loads(path.with_name('meta.json').read_text());rr=json.loads(path.with_name('authored_mass.json').read_text());z=dict(np.load(path));z.update(mass=np.array(rr['mass_kg']),initial_object_twist=twist(z['T']))
    orig=mj.mj_contactForce;peak=[0.,{}];start=[None]
    def traced(model,d,cidx,ff):
        v=orig(model,d,cidx,ff);con=d.contact[cidx];types={int(model.geom_contype[con.geom1]),int(model.geom_contype[con.geom2])}
        if types=={1,2} and (ff[0]>peak[0] or start[0] is None):
            rec=dict(t=float(d.time),frame=round(float(d.time)*30+meta['frames'][0],2),gap_mm=round(float(con.dist)*1000,3),normal_N=round(float(ff[0]),3),geoms=[model.geom(gg).name for gg in [con.geom1,con.geom2]],world=con.pos.tolist())
            if start[0] is None:start[0]=rec
            if ff[0]>peak[0]:peak[:]=[ff[0],rec]
        return v
    mj.mj_contactForce=traced
    try:result=module.simulate(z,stage='hold')
    finally:mj.mj_contactForce=orig
    data=dict(meta=meta,peak=peak[1],first=start[0],trial=result,simulator_sha=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest());path.with_name('impact_source.json').write_text(json.dumps(data));print(meta['key'],meta['event'],data['peak'],flush=True)
if __name__=='__main__':
    for pat in sys.argv[1:]:
        for p in ART.glob(pat):
            if p.with_name('authored_mass.json').exists():diagnose(p)
