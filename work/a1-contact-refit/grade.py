"""Compare like-for-like frame counts, contact support, pose limits and high-percentile derivatives."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.spatial.transform import Rotation
root=Path(__file__).resolve().parent;run=root.parent;old=run/'a1-grasp-audit-1126'
read=lambda p:json.loads(Path(p).read_text())
sys.path.insert(0,str(run/'a1-joint-replan/code'))
from joints import limits
prior=np.load(run/'human41/output/worker-mocap-prior.npz');names=[v.split('/')[-1] for v in prior['names']]
def count(intervals):return sum(b-a+1 for a,b in intervals)
def length(directory,key):
    get=lambda sub:read(directory/sub/(key+'.json'))
    ev=get('result')['events'];on=get('onsets');table=get('tablemesh');body=get('body')
    geom=np.load(directory/'result'/(key+'.npz'))
    data={'穿目标表面':0,'穿桌面':sum(count(v) for v in table.values() if isinstance(v,list)),'穿机身':0,'物体先动':0,'肘内偏':0,'躯干包络':0,'运动中脱离':0,'双指支撑不足':0,'指垫出画':0,'前臂遮挡风险':0}
    if (directory/'housing'/(key+'.json')).exists():data['穿机身']=sum(count(v['ranges']) for v in get('housing')['events'])
    data['躯干包络']=sum(count(v['ranges']) for v in body.values())
    contact=[]
    for i,e in enumerate(ev):
        data['穿目标表面']+=count(e['penetr']);data['物体先动']+=count(on[i]['early']);data['肘内偏']+=count(e['elbow']);data['运动中脱离']+=count(e['gap']);data['双指支撑不足']+=count(e['two_gap'])
        data['指垫出画']+=count(e['out']);data['前臂遮挡风险']+=count(e['arc'])
        gaps=geom[str(i)+'gap'][-(e['end']-e['b']):]
        contact.append(round(float(np.percentile(gaps,95)),2))
    return data,contact
def joint_limits(path):
    z=np.load(path);js=[j for j,n in enumerate(names) if n.startswith(('L_','R_')) and (n[2:] in ('Clavicle','Upperarm','Forearm','Hand') or n[2:-1] in ('Thumb','Index','Mid','Ring','Pinky'))]
    m=prior['rest'][js,:3,:3].swapaxes(-1,-2)@z['local'][:,js,:3,:3]
    a=np.rad2deg(Rotation.from_matrix(m.reshape(-1,3,3)).magnitude()).reshape(len(m),-1)
    lim=np.array([limits(names[j])[0] for j in js])
    return dict(frames=int(np.any(a>lim+1,axis=1).sum()),peak=round(float(np.maximum(a-lim,0).max()),2))
def assess(k):
    cfg=read(root/'smooth'/k/'config.json');d=cfg['refit']['polish']
    before,gap0=length(old,k);after,gap1=length(root,k)
    smooth0,smooth1=d['before'],d['after']
    b_lim=joint_limits(cfg['refit']['baseline_worker']);a_lim=joint_limits(root/'smooth'/k/'worker.npz')
    reasons=[]
    if 'error' in read(root/'tablemesh'/(k+'.json')):reasons.append('桌面网格缺失，复验未决')
    for key in before:
        if key in ('指垫出画','前臂遮挡风险'):continue
        if after[key]>before[key]+(0 if before[key]==0 else max(2,round(.05*before[key]))):reasons.append(key)
    for metric in ['arm_velocity','arm_acceleration','arm_jerk','digits_velocity','digits_jerk']:
        b,a=smooth0[metric],smooth1[metric]
        if a[1]>b[1]*1.15+.12 or a[2]>b[2]*1.15+.5:reasons.append(metric)
    if any(a>max(3.0,b+1.0) for b,a in zip(gap0,gap1)):reasons.append('握持距离')
    if a_lim['peak']>b_lim['peak']+4 or a_lim['frames']>b_lim['frames']+max(5,.07*cfg['source_frames']):reasons.append('关节限位')
    for k2 in ('指垫出画','前臂遮挡风险'):
        if after[k2]>before[k2]+max(6,round(before[k2]*.08)):reasons.append(k2)
    cut=sum(before[k]-after[k] for k in ['穿目标表面','穿桌面','穿机身','躯干包络','肘内偏','物体先动'])
    return dict(key=k,before=before,after=after,pad_gap_p95_mm=[gap0,gap1],limits=[b_lim,a_lim],smoothness=[smooth0,smooth1],rejections=reasons,net_reduced_frames=cut)
if __name__=='__main__':
    (root/'scores').mkdir(exist_ok=True)
    for p in sorted((root/'verified').glob('*.json')):
        out=root/'scores'/p.name
        if out.exists():continue
        x=assess(p.stem);tmp=out.with_suffix('.new');tmp.write_text(json.dumps(x,ensure_ascii=False));tmp.replace(out)
