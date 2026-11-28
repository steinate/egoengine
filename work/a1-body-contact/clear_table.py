"""Apply the minimum smooth upward glide to keep the native hand envelope above the prior table clearance."""
from scapula import *
from scipy.ndimage import maximum_filter1d
from inspect_pose import table
from qualify_digit_fit import certify,inspect_grasp
def correct(k,source,number):
    src=root/'candidates'/str(source)/k;dst=root/'candidates'/str(number)/k
    d=dict(np.load(src/'worker.npz'));orig=dict(np.load(reg/k/'worker.npz'));gs=[h.fk(x['local'],x['world_transform']) for x in [d,orig]]
    cfg=read(reg/k/'config.json');eq,top=table(cfg['views'][cfg['default_view']]['input'])
    for s in 'LR':
        M=sparse.load_npz(run/'a1-idle-review'/(s+'.npz'));correction=[]
        for i in range(len(gs[0])):
            def gap(g):
                v=cloud(M,g[i]);return np.maximum((v[:,:2]@eq[:,:2].T+eq[:,2]).max(1),v[:,2]-top).min()
            correction.append(max(0,min(0,gap(gs[1]))-gap(gs[0])))
        dy=gaussian_filter1d(maximum_filter1d(correction,13),2);j=h.idx(s+'_Clavicle')
        d['local'][:,j,:3,3]+=gs[0][:,h.parents[j],2,:3]*dy[:,None]
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),table_source=source))
    inspect(k,dst/'worker.npz','audits/'+str(number));check(k,dst,number);inspect_grasp(k,dst);certify(k,number,True)
if __name__=='__main__':correct(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
