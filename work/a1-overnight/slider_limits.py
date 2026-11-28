"""Read the physical source limits and neutral origin of each USD slider in the recorded asset."""
from qualification import *
from pxr import UsdPhysics
def get(k):
    m=specs[k]['input'];f=Path(m['original'])/'scene-check.json';meta=read(f)['joint_fit'];print(k,'source',meta.get('info'),meta.get('cache'),flush=True)
    cache=np.load(meta['cache'],allow_pickle=False)
    print('cache',[(n,cache[n].tolist() if cache[n].size<4 else list(cache[n].shape)) for n in cache.files if n in ('asset','scale','joint','origin','axis','limits')],flush=True)
    st=Usd.Stage.Open(str(cache['asset']));print('units',UsdGeom.GetStageMetersPerUnit(st),flush=True)
    for p in st.Traverse():
        if p.IsA(UsdPhysics.PrismaticJoint):print(str(p.GetPath()),[(v.GetName(),v.Get()) for v in p.GetAttributes() if v.GetName() in ('physics:lowerLimit','physics:upperLimit','physics:axis','physxJoint:jointFriction','drive:linear:physics:stiffness','drive:linear:physics:damping','drive:linear:physics:targetPosition')],flush=True)
    print('original_q',meta.keys(),{i:meta[i] for i in ('q0','q1','travel','q_min','q_max','scale','unit') if i in meta},flush=True)
if __name__=='__main__':
 for k in ['push_the_storagefurniture_right_arm_middle','push_the_storagefurniture_left_arm_top']:
    try:get(k)
    except Exception:print(traceback.format_exc(),flush=True)
