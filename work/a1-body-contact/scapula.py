"""Use small, smooth scapular translations to preserve pad positions at a rotational reach limit."""
from body import *
from scipy.ndimage import gaussian_filter1d
from contact import skin_points
from validate import check
def fit(k,source,number):
    src=root/'candidates'/str(source)/k;dst=root/'candidates'/str(number)/k
    d=dict(np.load(src/'worker.npz'));orig=dict(np.load(reg/k/'worker.npz'))
    g,g0=[h.fk(x['local'],x['world_transform']) for x in (d,orig)];cfg=read(reg/k/'config.json');result={}
    frames=np.arange(len(g))
    for s in 'LR':
        j=h.idx(s+'_Clavicle');intervals=cfg['idle_arm_solution']['sides'][s]['contacts']
        if not intervals:continue
        hold=np.zeros(len(g),bool)
        for b,z in intervals:hold[b:z]=1
        err=(skin_points(run,s,g0)-skin_points(run,s,g)).mean(1)
        idx=np.flatnonzero(hold);trans=np.stack([np.interp(frames,idx,x[idx]) for x in err.T],1)
        w=np.zeros(len(g))
        for b,z in intervals:w=np.maximum(w,np.clip(np.minimum(frames-b+24,z+23-frames)/24,0,1))
        trans=gaussian_filter1d(trans,2,axis=0)*(w*w*(3-2*w))[:,None]
        trans*=np.minimum(1,.018/np.maximum(np.linalg.norm(trans,axis=1),1e-12))[:,None]
        if number==74:trans*=.63
        d['local'][:,j,:3,3]+=(g[:,h.parents[j],:3,:3].transpose(0,2,1)@trans[...,None])[...,0]
        result[s]=dict(max_mm=round(float(1000*np.linalg.norm(trans,axis=1).max()),2),step_mm=round(float(1000*np.linalg.norm(np.diff(trans,axis=0),axis=1).max()),2))
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d)
    meta=read(src/'solver.json');meta['scapular_glide']=result;meta['scapular_source']=source;write(dst/'solver.json',meta)
    inspect(k,dst/'worker.npz','audits/'+str(number));check(k,dst,number)
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
