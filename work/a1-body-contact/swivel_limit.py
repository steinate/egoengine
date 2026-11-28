"""Project the elbow swivel sequence onto native angular limits while maintaining the original wrist."""
from camera_swivel import *
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
def solve(k,num):
    src=root/'final'/k;dst=root/'candidates'/str(num)/k
    d=dict(np.load(src/'worker.npz'));l=d['local'];g=h.fk(l,d['world_transform']);ix,_=arm(h,l,g,'L');n=len(g)
    center=g[:,ix[1],:3,3];wrist=g[:,ix[3],:3,3];axis=wrist-center;axis/=np.linalg.norm(axis,axis=1)[:,None]
    par,up,fore,hand=[g[:,j,:3,:3] for j in ix]
    phi=np.deg2rad(read(root/'candidates/88'/k/'solver.json')['elbow_swivel_deg'])
    for it in range(180):
        S=Rotation.from_rotvec(axis*phi[:,None]).as_matrix()
        l[:,ix[1],:3,:3]=par.transpose(0,2,1)@S@up;l[:,ix[-1],:3,:3]=fore.transpose(0,2,1)@S.transpose(0,2,1)@hand
        q=project(params(h,l,ix),h,ix);l[:,ix,:3,:3]=h.rest[ix,:3,:3]@mats(q);bad=np.zeros(n,bool)
        for j in ix:
            r=l[:,j,:3,:3]
            for lag,cap in [(1,h.cap[j,1]),(15,h.cap[j,2])]:
                flags=geo(r[:-lag].transpose(0,2,1)@r[lag:])>cap+.01
                for o in range(lag+1):bad[o:o+len(flags)]|=flags
        if not bad.any():break
        mask=gaussian_filter1d(maximum_filter1d(bad.astype(float),13),4)
        phi*=1-.07*mask
    dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),projected_swivel_deg=np.rad2deg(phi).round(5).tolist()))
    inspect(k,dst/'worker.npz','audits/'+str(num));check(k,dst,num);certify(k,num,True)
if __name__=='__main__':solve(sys.argv[1],int(sys.argv[2]))
