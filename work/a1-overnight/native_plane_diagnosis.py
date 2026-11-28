"""Determine initial pose drift at several independently motivated tabletop heights with the exact native collision mesh."""
from native_fixture_trial import *
def trial(args):
    path,h=args;z,delta,cook,info=native_scene(path)
    k=info['key'];v=info['variant'];c=z['table_corners'].copy();c[:,2]=h
    res=module.simulate(dict(z,table_corners=c),mu=.65,stage='full',record=True)
    xyz=res.pop('xyz');rot=res.pop('rot');b=int(z['b']);T=z['T']
    dr=np.linalg.norm(xyz-T[:,:3,3],axis=1)*1000
    da=Rotation.from_matrix(rot@T[:,:3,:3].transpose(0,2,1)).magnitude()*180/np.pi
    rec=dict(task=k,worker=info['worker_sha256'],support_height_m=h,full=res,at_grasp_mm=dr[b],at_grasp_deg=da[b],fall_in_first_10mm=1000*(xyz[0,2]-xyz[10,2]),first_frame_over10mm=next((i for i,y in enumerate(dr) if y>10),None))
    out=ART/'native_support_sensitivity'/k;out.mkdir(exist_ok=True,parents=True)
    (out/(v+'-'+str(round(h*1e6))+'.json')).write_text(json.dumps(rec))
    print(k,round(h,4),round(dr[b],1),round(da[b],1),res['passed'],res['contact_fraction'],flush=True)
if __name__=='__main__':
    v='overnight_native_unloaded';k='insert_the_flower_in_vase_right_arm';p=ART/'passive'/v/k/'probe.npz'
    # Published tabletop and base of the stationary fixture; intermediate points are ablations, not accepted calibrations.
    w=json.loads((ART/'table_witness'/(k+'.json')).read_text())
    heights=[w['measured_table'],w['witness_height'],w['objects'][w['object']]['z_min'],w['witness_height']-.003,w['witness_height']+.003]
    with ProcessPoolExecutor(3) as pool:list(pool.map(trial,[(p,h) for h in heights]))
