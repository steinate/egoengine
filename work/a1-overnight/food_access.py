"""Fit the separate food mesh and hand to the passive load and real appliance shell."""
from handle_ik import *
from appliance import audit
from support_test import run_one as support
from carry_probe import build
V='overnight_food_access'
if __name__=='__main__':
    k='heat_the_food_in_the_microwave';v='overnight_free_reach';src=worker_path(k,v);z=dict(np.load(src));x=z['local'].copy();j=next(i for i,e in enumerate(specs[k]['windows']) if e.get('mode')=='food');e=specs[k]['windows'][j]
    rec=fit_grip(k,j,e,x,z,fk(x,prior['parents'],z['world_transform']),solid=True,transport=True,force_balance=True,housing=True)
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=v,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),hand_solver_sha256=sha(HERE/'handle_ik.py'),food=rec)))
    evaluate(k,V);assess((V,k));audit(k,V);support((k,V));build(k,V);print(k,summarize(k,V)['geometry_reasons'])
