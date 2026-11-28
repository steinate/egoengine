"""Realize selected native-collider rollouts on the actual Worker then export an independent probe."""
from paired_probe import prepare
from qualification import *
from lock import realize,ease
from parts import audit_part
from support_test import run_one
from scipy.spatial.transform import Rotation as R
def apply(k):
    rec=read(HERE/'native_grip_search'/k/'recipe.json');parent=rec['parent'];v='overnight_native_rollout';src=worker_path(k,parent);assert sha(src)==rec['parent_sha256'];z=dict(np.load(src));x=z['local'].copy();wld=z['world_transform'];g=fk(x,prior['parents'],wld);s=specs[k]['windows'][0]['side'][0].upper();a,b=rec['frames'];ph=np.arange(len(x));mix=ease((ph-a+24)/24)*ease((b+23-ph)/24);angles=rec['digit_rad'];bones=[names.index(s+'_'+d+str(j)) for d in DIGITS for j in (1,2,3)];sign=1 if s=='R' else -1
    for d,digit in enumerate(DIGITS):
        for j,m in enumerate((.4,1.,.7),1):
            h=bones[3*d+j-1];rv=np.zeros((len(x),3));rv[:,2]=sign*angles[d]*m*mix
            if j==1:
                if d==0:rv[:,0]=angles[5]*mix;rv[:,1]=angles[6]*mix
                else:rv[:,0]=angles[7]*sign*(d-2.5)*mix
            x[:,h,:3,:3]=x[:,h,:3,:3]@R.from_rotvec(rv).as_matrix()
    probe=np.load(HERE/'passive'/parent/k/'probe.npz');T=probe['T'];assert len(T)==len(x)
    tw=g[:,names.index(s+'_Hand')].copy();tw[:,:3,3]+=(T[:,:3,:3]@np.asarray(rec['material_wrist_m'])[:,None])[:,:,0]*mix[:,None];realize(x,g,s,tw)
    dest=folder/v/k;dest.mkdir(exist_ok=True,parents=True);np.savez_compressed(dest/'worker.npz',**dict(z,local=x));parent_cfg=read(src.with_name('config.json')) if src.with_name('config.json').is_file() else {};inherit={key:parent_cfg[key] for key in ('root_offset_m','scene_override') if key in parent_cfg};(dest/'config.json').write_text(json.dumps(dict(**inherit,parent=parent,parent_sha256=sha(src),solver_sha256=sha(__file__),native_rollout=rec,worker_sha256=sha(dest/'worker.npz'))))
    evaluate(k,v);assess((v,k));audit_part((k,v));run_one((k,v));prepare(k,v);print(k,summarize(k,v)['geometry_reasons'],flush=True)
