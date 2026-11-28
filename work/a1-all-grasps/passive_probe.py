"""Rebuild the existing passive rigs' finger collision hulls from this exact Worker solve."""
from review import *
from accept import choose
from scipy.spatial import ConvexHull
rigs={'hang_the_cup_on_rack_left_arm':None,'insert_the_flower_in_vase_left_arm':None,'insert_the_markpen_in_penholder_left_arm':None,'pull_the_storagefurniture_left_arm_bottom':'drawer-rim','rotate_the_left_hearth_right_arm_clockwise':'knob'}
def export(k,rig):
    probe=(run/'a1-hoi-refinement/three-task'/rig if rig else run/'a1-hoi-quality'/k/'physics')/'probe.npz'
    original=dict(np.load(probe));row=specs[k];e=row['windows'][0];s=e['side'][0].upper()
    if len(original['T'])!=row['frames'] or int(original['b'])!=e.get('start',e.get('begin')):raise ValueError(k+' passive rig alignment')
    v=os.environ.get('GRIP_VARIANT') or choose(k) or ('refined' if (folder/'refined'/k/'worker.npz').exists() else 'locked')
    motion=Path(row['input']['worker']) if v=='before' else folder/('candidate' if v=='after' else v)/k/'worker.npz'
    if os.environ.get('GRIP_MOTION'):motion=Path(os.environ['GRIP_MOTION'])
    z=np.load(motion);g=fk(z['local'],prior['parents'],z['world_transform']);sk=skins[s]
    verts=np.stack([sk.points(M)*.001 for M in g]);dom=sk.bones[sk.coeff[:,:,3].argmax(1)]
    f=(int(original['b'])+int(original['e']))//2
    for key in list(original):
        if not key.startswith('after_g_'):continue
        bone=key.removeprefix('after_g_');i=names.index(bone);P=verts[:,dom==i];pos=P.mean(1);P=P-pos[:,None];base=P[f]
        u,_,vh=np.linalg.svd(base.T@P);u[:,:,-1]*=np.linalg.det(u@vh)[:,None]
        original[key]=base[ConvexHull(base).vertices];original['after_pos_'+bone]=pos;original['after_rot_'+bone]=(u@vh).transpose(0,2,1)
    out=folder/os.environ.get('GRIP_OUTPUT','passive')/k;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'probe.npz',**original)
    (out/'meta.json').write_text(json.dumps(dict(variant=v,key=k,worker_sha256=sha(motion),mechanism=rig.split('-')[0] if rig else None)))

if __name__=='__main__':
    for k,rig in rigs.items():
        if not args or k in args:export(k,rig)
