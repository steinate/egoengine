"""Read-only native distal-thumb audit for every non-approved source task."""
from precision_contact import *
from thumb_constraints import NativeThumb


def run():
    root=dest/'affordance-review'
    templates={s:Precision('insert_the_markpen_in_penholder_'+side+'_arm',0)
               for s,side in [('R','right'),('L','left')]}
    models={s:NativeThumb(c) for s,c in templates.items()}
    reports=[]
    for row in read(root/'audit.json'):
        if row['human_approved']:continue
        key=row['task'];path=dest/key/'worker.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['worker_sha256']
        local=np.load(path)['local'];task=read(dest/key/'task.json');sides={}
        for side in 'LR':
            ids=templates[side].ids[0]
            delta=tr(rest[ids,:3,:3])@local[:,ids,:3,:3]
            values=models[side].measure(delta)
            active=np.zeros(len(local),bool)
            for event in task['events']:
                if event['side'][0].upper()==side:
                    start=event.get('start',event.get('begin'))
                    end=event.get('end_exclusive',event.get('end'))
                    if start is None or end is None:raise ValueError((key,event))
                    active[start:end]=True
            axial=abs(values['axial_component_deg'])
            # A diagnostic threshold, not a claim that arbitrary 15-degree
            # axial rotation is physiological. New candidates use exact hinges.
            severe=(axial>15).any(1)&active
            sides[side]=dict(active_frames=int(active.sum()),severe_axial_frames=np.flatnonzero(severe).tolist(),
                             peak_axial_deg=axial[active].max(0).tolist() if active.any() else [0.,0.],
                             peak_off_hinge_deg=values['off_hinge_deg'][active].max(0).tolist() if active.any() else [0.,0.])
        reports.append(dict(task=key,source_sha256=row['worker_sha256'],sides=sides))
    result=dict(scope='Native asset diagnostic; active frames only; no clinical certification',
                checked=len(reports),severe_tasks=sum(any(s['severe_axial_frames'] for s in r['sides'].values()) for r in reports),
                calibration={s:m.recipe() for s,m in models.items()},reports=reports)
    (root/'native-thumb-audit.json').write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k not in ['reports','calibration']})


if __name__=='__main__':run()
