"""Apply the force-ranked grip while preserving wrist orientation and native bone lengths."""
from sandwich_pinch import *
def arc(src,target):
    a=unit(src);b=unit(target);k=np.cross(a,b)
    return axisrot(unit(k),np.arctan2(np.linalg.norm(k,axis=-1),(a*b).sum(-1)))
def carry():
    z0=dict(np.load(out/'phase2/worker.npz'));x=z0['local'].astype(float);g=fk(x,parents,world);root=np.flatnonzero(parents<0)[0];f=np.arange(len(x));wt={};ds={}
    for j,e in enumerate(row['events']):
        s=e['side'];a=e['start'];wt[s]=ease((f-a+64)/64)
        old=np.load(out/'phase2'/(s+'.npz'));new=np.load(out/('physical-'+s+'.npz'))
        ds[s]=mv(fields[j].T[:,:3,:3],new['M'][:3,3]-old['M'][:3,3])*wt[s][:,None]
        ids=finger_bones(s);x[:,ids,:3,:3]=qslerp(x[:,ids,:3,:3],new['shape'],wt[s][:,None,None,None])
    # A small scapular glide shares the load between shoulders after the wrist pose is fixed.
    # Split it into a rigid root offset, clavicle swing and a measured residual translation at the girdle.
    # Native arm segment lengths, elbow bend, forearm twist and wrist pose are preserved.
    root_shift=(ds['L']+ds['R'])/2
    shoulder_axis=unit(g[:,jids('R')[0],:3,3]+ds['R']-g[:,jids('L')[0],:3,3]-ds['L'])
    offsets=np.stack([((g[:,jids(s)[1],:3,3]+ds[s]-g[:,names.index('Spine02'),:3,3]-root_shift)*shoulder_axis).sum(1) for s in 'LR'])
    speed=np.diff(offsets,axis=1)
    lower=speed.max(axis=0)-.00794;upper=speed.min(axis=0)+.00794
    if np.any(lower>upper):raise ValueError('Incompatible elbow movements')
    adjustment=np.r_[0.,np.cumsum(np.clip(np.zeros(len(f)-1),lower,upper))]
    root_shift+=shoulder_axis*adjustment[:,None]
    x[:,root,:3,3]+=root_shift@world[:3,:3]
    for s in 'LR':
        u,h,w=jids(s);c=parents[u];pc=parents[c]
        ray=g[:,u,:3,3]-g[:,c,:3,3];target=ray+ds[s]-root_shift
        rot=arc(ray,target);residual=target-mv(rot,ray)
        if np.linalg.norm(residual,axis=1).max()>.008:raise ValueError('Excess shoulder glide')
        x[:,c,:3,3]+=mv(tr(g[:,pc,:3,:3]),residual)
        x[:,c,:3,:3]=tr(g[:,pc,:3,:3])@rot@g[:,c,:3,:3]
        x[:,u,:3,:3]=tr(rot@g[:,c,:3,:3])@g[:,u,:3,:3]
    return x
if __name__=='__main__':audit_save(carry())
