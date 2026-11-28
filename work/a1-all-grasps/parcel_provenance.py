"""Verify unchanged input streams and the table-to-hand contact window for the saved release."""
from parcel_contact_smooth import *
from accept import prepare
def main():
    dest=folder/'parcel_glide'/KEY;cfg=read(dest/'config.json');src=dict(np.load(folder/BASE/KEY/'worker.npz'));z=dict(np.load(dest/'worker.npz'))
    for name in z:
        if name!='local':assert np.array_equal(src[name],z[name]),name
    active=[names.index('L_'+s) for s in ['Clavicle','Upperarm','Forearm','Hand']]
    untouched=np.setdiff1d(np.arange(z['local'].shape[1]),active)
    assert np.array_equal(src['local'][:,untouched],z['local'][:,untouched])
    assert np.array_equal(src['local'][...,:3,3],z['local'][...,:3,3])
    b=fk(src['local'],prior['parents'],src['world_transform']);g=fk(z['local'],prior['parents'],z['world_transform']);ids=np.unique(np.concatenate(skins['L'].tip))
    delta=[np.linalg.norm(skins['L'].points(g[f])[ids]-skins['L'].points(b[f])[ids],axis=1).max() for f in range(CONTACT,len(g))]
    original=specs[KEY]['input'];lay=Path(original['layout']);cfg['invariants']=dict(finger_joints_identical=True,other_joints_identical=True,time_and_source_indices_identical=True,source_stage_sha256=sha(Path(original['stage'])),layout_motion_sha256=sha(lay/'motion.npz'),layout_fit_sha256=sha(lay/'fit.json'),hold_digit_surface_max_change_mm=float(max(delta)))
    (dest/'config.json').write_text(json.dumps(cfg));prepare(KEY,'parcel_glide');print(cfg['invariants'],flush=True)
if __name__=='__main__':main()
