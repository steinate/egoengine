"""Apply the payload-tested bilateral adjustment on the original native wrists and re-export actual skin contacts."""
from tray_sequence import *
from lock import realize,ease
from parts import audit_part
VERSION='overnight_balanced_payload'
def fit(guide_name='tray-balance-input.json',version=VERSION):
    guide=read(HERE/guide_name);src=worker_path(K,V);assert guide['parent_worker']==sha(src)
    pick=guide['tested'][0];z=dict(np.load(src));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);fr=np.arange(len(x))
    for i,s in enumerate('LR'):
        j,e=next((j,e) for j,e in enumerate(specs[K]['windows']) if e['object']=='place_object' and e['side'][0].upper()==s)
        _,T=extract(K,j);eps=np.asarray(pick['material_mm'][i])*.001;W=g[:,names.index(s+'_Hand')].copy();u=ease((fr-e['start']+30)/30)*ease((e['end_exclusive']+20-fr)/21)
        W[:,:3,3]+=(T[:,:3,:3]@eps)*u[:,None];realize(x,g,s,W)
    d=folder/version/K;d.mkdir(parents=True,exist_ok=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x))
    (d/'config.json').write_text(json.dumps(dict(parent=V,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),search_sha256=sha(HERE/guide_name),material_offsets_mm=pick['material_mm'])))
    build(K,version);p=HERE/'airborne'/version/K/'1';old=HERE/'airborne'/V/K/'1'
    assert read(p/'meta.json')['frames']==read(old/'meta.json')['frames']
    import shutil
    shutil.copy(old/'cargo.npz',p/'cargo.npz')
    evaluate(K,version);assess((version,K));audit_part((K,version));run_one((K,version));print(summarize(K,version)['geometry_reasons'])
if __name__=='__main__':fit()
