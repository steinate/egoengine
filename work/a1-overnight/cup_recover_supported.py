"""Recover physically load-bearing poses for one hand and record their native joints before finger cleanup."""
from cup_grasp_dynamics import *
from finger_coordination import audit

def bank():
    src,z,G,eq,h=setup(v=PARENT)
    k=K;j=1;s='R';e=specs[k]['windows'][j];tri,T=extract(k,j);field=exterior_field(tri)
    ref=HERE/'cup_collision'/k;parts=dict(np.load(ref/'parts.npz'))
    dest=HERE/'cup_supported_seeds'/k/s;dest.mkdir(parents=True,exist_ok=True)
    grade,records=physics_selection(k,j,z,e,collision_parts=parts,finger_control=closing_forces)
    mat=lateral_patch(tri,patch(k,j),1)
    def record(y,m,i):
        cost,rec=grade(y,m,i)
        if rec['trials']['nominal']['passed']:
            side=s;sk=skins[side];a,b=e['begin'],e['end'];g=fk(y,prior['parents'],z['world_transform'])
            graph=crossings(sk.points(g[(a+b)//2]),sk,g[(a+b)//2],side)
            review=audit(y,prior['rest'],names,side,a,b)
            path=dest/(str(i)+'.npz');np.savez_compressed(path,**dict(z,local=y))
            (dest/(str(i)+'.json')).write_text(json.dumps(dict(worker=sha(path),source=sha(src),physics=rec,cross=graph,review=review),default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v)))
            print('load-bearing R',i,rec['trials']['nominal'],graph,review['failed_frames'],flush=True)
        return cost,rec
    fit_grip(k,j,e,z['local'].copy(),z,G,transport=True,pad_preload=True,force_balance=True,native_field=field,table_floor=h,candidate_grade=record,patch_override=mat)
