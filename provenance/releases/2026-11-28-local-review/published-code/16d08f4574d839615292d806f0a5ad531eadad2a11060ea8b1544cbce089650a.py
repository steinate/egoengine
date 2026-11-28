"""Measure actual palmar patches on opposing slice faces through contact and lift."""
from sandwich_pinch import *
def measure(file):
    pose=np.load(file);g=fk(pose['local'],parents,pose['world_transform']);results={}
    for j,e in enumerate(row['events']):
        s=e['side'];sk=skins[s];ff=fields[j];a=e['start'];b=e['end_exclusive'];n=np.load(out/(s+'.npz'))['normal']
        support='bread_shelf_0' if s=='L' else 'cheese_plate_0'
        fixture=Field(A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects'/support/'field.npz')
        patches=pad_geometry(rig,sk,A/'a1-slender-grip/a1-slender-grip'/('skin-'+s+'.npz'),s)[1]
        good=[];support_depth=[];depth=[];pad_track=[];contacts_at_onset=None
        for inds in np.array_split(np.arange(a-50,b),max(1,(b-a+50)//28)):
            v=whole_skin(g[inds],sk);sd=ff.query(v,inds);S=fixture.query(v,inds)
            support_depth.extend(np.maximum(0,-S.min(1))*1000)
            normal=mv(ff.T[inds,:3,:3],n)
            tall=[]
            for d,ids in enumerate(patches):
                vv=v[:,ids];nn=(ff.query(vv+.0006*normal[:,None],inds)-ff.query(vv-.0006*normal[:,None],inds))/.0012
                mask=(nn*(1 if d==0 else -1)>.35)&(abs(sd[:,ids])<=.0035)
                tall.append(mask.sum(1)>=3)
            tall=np.stack(tall,1);inside=inds>=a;good.extend(tall[inside].tolist());depth.extend(np.maximum(0,-sd.min(1)[inside])*1000)
            centers=np.stack([v[:,u].mean(1) for u in patches],1);pad_track.extend(((centers-ff.T[inds,None,:3,3])@ff.T[inds,:3,:3])[inside].tolist())
            if e['motion_onset'] in inds:contacts_at_onset=tall[inds==e['motion_onset']][0].tolist()
        gg=np.array(good);tracks=np.array(pad_track);slip=np.linalg.norm(tracks-tracks[:1],axis=2)*1000
        results[s]=dict(hold_frames=b-a,thumb_and_two=int((gg[:,0]&(gg[:,1:].sum(1)>=2)).sum()),thumb_and_one=int((gg[:,0]&gg[:,1:].any(1)).sum()),all_five=int(gg.all(1).sum()),each=gg.sum(0).tolist(),motion_onset=e['motion_onset'],onset=contacts_at_onset,contact_depth_max_mm=max(depth),support_depth_max_mm=max(support_depth),support_worst_frame=a-50+int(np.argmax(support_depth)),pad_slip_p95_mm=float(np.percentile(slip,95)))
    return results
if __name__=='__main__':
    report={k:measure(f) for k,f in [('before',p/'worker.npz'),('after',out/'worker.npz')]};(out/'pad-qa.json').write_text(json.dumps(report,indent=2));print(report)
