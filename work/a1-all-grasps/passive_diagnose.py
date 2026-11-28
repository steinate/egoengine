"""Separate pre-grasp object drift from loss of grip during the recorded carry."""
from passive_local import *
from scipy.spatial.transform import Rotation
def diagnose(p):
    r=json.loads(p.with_name('result.json').read_text())
    if r['mechanism'] is not None:return
    z=dict(np.load(p));a,b=int(z['b']),int(z['e']);src=z['T']
    def pose_error(out):
        shift=np.linalg.norm(src[a,:3,3]-out['xyz'][a])*1000
        angle=np.rad2deg(Rotation.from_matrix(src[a,:3,:3].T@out['rot'][a]).magnitude())
        return [round(float(shift),2),round(float(angle),2)]
    actual=module.simulate(z,stage='full',record=True)
    handfree={k:v for k,v in z.items() if not k.startswith('after_g_')}
    free=module.simulate(handfree,stage='full',record=True)
    carry=module.simulate(z,stage='carry')
    d=dict(key=r['key'],frame=a,with_hand_before_grasp_mm_deg=pose_error(actual),without_hand_before_grasp_mm_deg=pose_error(free),isolated_carry=carry)
    p.with_name('diagnosis.json').write_text(json.dumps(d,indent=2));print(r['key'],d,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(diagnose,Path(sys.argv[1]).glob('*/probe.npz')))
