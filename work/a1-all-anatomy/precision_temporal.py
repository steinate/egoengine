"""Refine elbow continuity without changing the episode camera or object trajectory."""
from precision_motion import *
from cube_temporal import stabilize
def run(k):
    c=PinchMotion(k,0);o=dest/'affordance-review'/k;N=len(c.z['local']);W=c.z['world_transform'];data=read(o/'candidates.json');ff=np.arange(c.a,c.b)
    for r in data:
        if r['bad'] or r['cross_frames'] or r['contact_fraction']<.95 or r['hand_depth_max_mm']>4:continue
        name=Path(r['seed']).stem+'-motion';x=np.load(o/(name+'.npz'))['local']
        y=stabilize(c,x,.8).astype(x.dtype);G=fk(y,parents,W);q,bad=limits(y,G,c.s);cross=hits_all(G,c.sk);d=c.field.query(whole_skin(G[ff],c.sk),ff)*1000;contact=(abs(d[:,c.pads[0]]).min(1)<3)&(abs(d[:,c.pads[1]]).min(1)<3)
        new=dict(r,elbow=q['肘横移'],bad=int(bad.sum()),cross_frames=np.flatnonzero(cross).tolist(),contact_fraction=float(contact.mean()),hand_depth_max_mm=float(-d.min()),motion=motion(G,y)[c.s],peak_joint_step_deg=max(peakrot(y[:,j,:3,:3]) for j in [*jids(c.s),*c.ids.ravel()]))
        new['passed_geometry']=bool(not bad.any() and not cross.any() and contact.mean()>=.95 and -d.min()<4 and q['肘横移']['max']<=8 and new['peak_joint_step_deg']<6)
        new['status']='awaiting_visual_and_free_object_test' if new['passed_geometry'] else 'rejected_before_render'
        np.savez_compressed(o/(name+'-smooth.npz'),**dict(c.z,local=y));(o/(name+'-smooth.json')).write_text(json.dumps(new));print(k,name,new['status'],q['肘横移']['max'],new['peak_joint_step_deg'],float(-d.min()),flush=True)
if __name__=='__main__':run(sys.argv[1])
