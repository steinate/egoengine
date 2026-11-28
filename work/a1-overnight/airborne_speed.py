"""Control for velocity already present when the conditional airborne trial starts."""
from airborne_local import *
from scipy.spatial.transform import Rotation
def twist(T):
    return np.r_[(T[1,:3,3]-T[0,:3,3])*30,Rotation.from_matrix(T[0,:3,:3].T@T[1,:3,:3]).as_rotvec()*30]
def one(p):
    scene=dict(np.load(p));q=json.loads(p.with_name('meta.json').read_text());v=twist(scene['T'])
    measures={}
    for mass in (.05,.15):
        measures[str(mass)]=module.simulate(dict(scene,initial_object_twist=v,mass=np.array(mass)),stage='hold')
    p.with_name('initial_velocity.json').write_text(json.dumps(dict(worker=q['worker'],initial_twist=v.tolist(),trial=measures)))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(one,[f for f in ART.glob('airborne/*/*/*/probe.npz') if not f.with_name('initial_velocity.json').exists()]))
