"""Inventory solve provenance by matching each saved native motion to the release digest."""
from pathlib import Path
import json, hashlib,sys
ROOT=Path(__file__).resolve().parent;RUN=ROOT.parent
sys.path.insert(0,str(RUN/'a1-joint-replan/code'))
from verify import windows
from joints import read, write
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gather():
    selected=read(ROOT/'selected.json');standard=RUN/'a1-joint-replan'
    stages=[standard/n for n in ('plans','polished','refined','remedy','precision','surface','light','swivel','upperarm','settled','native','clear','clear2','locked','locked2','special','palm','handle','glass','glass2','wrap','wrap_settled','can_correct')]
    for k,expected in selected.items():
        m=read(RUN/'a1-recorded-camera/tasks'/k/'input.json');paths=[]
        for stage in stages:
            f=(stage/'final'/k/'check.json')
            if not f.exists():f=stage/k/'check.json'
            if f.exists():
                c=read(f);paths.append(dict(stage=str(f.parent.relative_to(RUN)),method=c.get('method'),worker_sha256=c.get('sha256'),matches_release=c.get('sha256')==expected))
        candidates=[ROOT/'production/final'/k,ROOT/'planes_final/final'/k,RUN/'a1-fold-release/cuff25/final'/k,standard/'final'/k]
        for stage in sorted((RUN/'a1-grasp-side').glob('*/final/'+k)):
            if (stage/'worker.npz').exists() and (stage/'verify.json').exists() and read(stage/'verify.json').get('worker')==expected:candidates.append(stage)
        match=next((p for p in candidates if (p/'worker.npz').exists() and digest(p/'worker.npz')==expected),None)
        if match is None:raise RuntimeError('Published motion missing: '+k)
        extra={f.name:read(f) for f in match.glob('*.json') if f.name not in ('source.json','verify.json','axes.json','check.json','publication.json') and f.stat().st_size<200000}
        cfg=dict(key=k,source_motion=m['worker'],source_sha256=m['worker_sha256'],source_recording=m['robot'],source_scene=m['stage'],episode=m['parquet'],source_frames=m['frames'],category=m['category'],layout=m['layout'],interaction_windows=windows(m),matched_motion_path=str(match.relative_to(RUN)),checkpoints=paths,solver_evidence=extra,assets=dict(layout_fit=m['layout']+'/fit.json' if m['layout'] else None),selected_method=read(match/'check.json').get('method'))
        write(ROOT/'provenance'/k/'config.json',cfg)
if __name__=='__main__':gather()
