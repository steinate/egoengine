"""Audit opposing real object normals for rigid precision-pinch events.

Proximity alone is not force closure. This is an additional rejection screen,
not a force/torque certificate. It leaves approved motions and videos untouched.
"""
from refine import *
from affordance_audit import intent


def main():
    root=dest/'affordance-review';approved=read(root/'human-approval.json');reports=[]
    for row in read(dest/'index.json'):
        key=row['key']
        if key in approved:continue
        selected=[(i,e) for i,e in enumerate(row['events']) if intent(key,e)=='slender_precision_pinch']
        if not selected:continue
        path=dest/key/'worker.npz';worker=dict(np.load(path))
        G=fk(worker['local'],parents,worker['world_transform']);fields=sources(row)
        for event,e in selected:
            field=fields[event]
            if not isinstance(field,Field):
                reports.append(dict(task=key,event=event,state='needs_deformable_or_part_geometry'))
                continue
            side=e['side'][0].upper();skin=skins[side];frames=np.arange(e['start'],e['end_exclusive'])
            dots=[];touch=[]
            for f in np.array_split(frames,max(1,len(frames)//24)):
                points=whole_skin(G[f],skin);signed=field.query(points,f)
                normal=[];distance=[]
                for pad in skin.tip[:2]:
                    nearest=np.argsort(abs(signed[:,pad]),axis=1)[:,:5]
                    p=points[np.arange(len(f))[:,None],np.asarray(pad)[nearest]]
                    grad=np.stack([(field.query(p+.0003*axis,f)-field.query(p-.0003*axis,f))/.0006
                                   for axis in np.eye(3)],axis=-1)
                    normal.append(unit(unit(grad).mean(1)))
                    distance.append(abs(signed[:,pad]).min(1))
                dots.extend((normal[0]*normal[1]).sum(1).tolist())
                touch.extend(((distance[0]<.003)&(distance[1]<.003)).tolist())
            dots=np.array(dots);touch=np.array(touch);valid=touch&(dots<-.6)
            report=dict(task=key,event=event,object=e.get('object'),side=side,
                        source_worker_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        proximity_only_fraction=float(touch.mean()),
                        opposed_contact_fraction=float(valid.mean()),
                        misleading_proximity_frames=frames[touch&~valid].tolist(),
                        opposition_dot_limit=-.6,
                        state='rejected_contact_normal_screen' if valid.mean()<.95 else 'requires_wrench_physics_and_visual_validation')
            reports.append(report)
            print(key,event,'near',round(report['proximity_only_fraction'],3),
                  'opposed',round(report['opposed_contact_fraction'],3),flush=True)
    (root/'opposed-contact-audit.json').write_text(json.dumps(dict(
        scope='rigid precision pinch only; normal opposition screening, not full force closure',
        reports=reports),indent=2))


if __name__=='__main__':main()
