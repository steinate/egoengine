"""Time-local evidence for moving-leaf surface violations on a native replay."""
from qualification import *
from appliance_witness import cross
def trace(k,v):
 e=specs[k]['windows'][0];z=np.load(worker_path(k,v));g=fk(z['local'],prior['parents'],z['world_transform']);geo=Geometry(run,dict(specs[k]['input'],key=k));tar=target_for(geo,e,z);s=e['side'][0].upper();sk=skins[s];tr=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];edge=np.unique(np.sort(tr[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0);res=[]
 for f,G in enumerate(g):
    P=sk.points(G);sc,M=tar(f);p=P*.001@M[:3,:3].T+M[:3,3];hit=cross(sc,p,edge,.05);pad=contact(P,sk,sc,M,'push');sd=sc.compute_signed_distance(tensor(p),nthreads=1,nsamples=3).numpy();res.append(dict(f=f,hits=len(hit),peak_edge_mm=max([d for _,d,_ in hit]+[0]),sdf_mm=round(-1000*float(sd.min()),1),pad=int(pad[1]),gap_mm=round(float(pad[2]),2)))
 d=HERE/'leaf_diagnosis'/v;d.mkdir(exist_ok=True,parents=True);(d/(k+'.json')).write_text(json.dumps(dict(key=k,variant=v,worker=sha(worker_path(k,v)),rows=res)))
 print(k,v,'windows',e['start'],e['end_exclusive'],'bad',[(i['f'],i['sdf_mm'],i['peak_edge_mm']) for i in res if i['hits']>=3 and i['sdf_mm']>9][:20],'missing',[(i['f'],i['pad']) for i in res[e['start']:e['end_exclusive']] if i['pad']<2][:15],flush=True)
if __name__=='__main__':
 for k,v in [('close_the_microwave_right_arm_part1','overnight_polish'),('close_the_microwave_right_arm_part1','overnight_hinge_impedance'),('close_the_microwave_left_arm_part1','overnight_hinge_faces'),('close_the_microwave_right_arm','overnight_hinge_impedance')]:
    try:trace(k,v)
    except Exception:print(traceback.format_exc(),flush=True)
