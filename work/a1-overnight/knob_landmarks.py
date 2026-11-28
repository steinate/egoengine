"""Rank native stove CAD using the released head video's visible knob caps and the measured base pose."""
from asset_identity import *
from scipy.optimize import minimize_scalar
marks={'rotate_the_right_hearth_right_arm_clockwise':('right',[211,84],[84,86]),'rotate_the_left_hearth_left_arm_clockwise':('left',[135,111],[249,112])}
def one(k):
    side,active,passive=marks[k];d=D/k;t=np.load(d/'trajectory.npz');rt=root_series(t,k)[0];q=np.load(d/'q-tracked.npy');rgb,K,C=view(d,t,'head',0);tp0=np.linalg.inv(C)@rt
    def project(v,scale):
        pt=(v*scale)@tp0[:3,:3].T+tp0[:3,3];pt[:,1:]*=-1;return pt[:,:2]/pt[:,2,None]*np.diag(K)[:2]+K[:2,2]
    def top(m):return np.quantile(m['v'][m['g']],[.03,.97],axis=0).mean(0)
    bank=list((D/'meshes'/('hearth_'+side)).glob('*npz'));other=list((D/'meshes'/('hearth_'+('right' if side=='left' else 'left'))).glob('*npz'));facts=[]
    for p in bank:
        m=loadcache(p);normal=m['v'];matches=[]
        for oo in other:
            n=loadcache(oo);v=n['v']
            # Left/right variants that share exact fixed geometry are matched without guessing the name mapping.
            if v.shape!=normal.shape or not np.allclose(v,normal,atol=1e-6):continue
            if np.linalg.norm(top(m)-top(n))>.01:matches.append(n)
        pos=np.stack([top(m)]+[top(n) for n in matches]);gt=np.array([active]+[passive for n in matches])
        def loss(scale):return np.mean(np.linalg.norm(project(pos,m['scale']*scale)-gt,axis=1)**2)
        opt=minimize_scalar(loss,bounds=(.72,1.28),method='bounded');pred=project(pos,m['scale']*opt.x);facts.append(dict(asset=p.stem,paired=int(len(pos)>1),factor=opt.x,rms=opt.fun**.5,pixels=pred.tolist()))
    print(k,sorted(facts,key=lambda d:d['rms'])[:8],flush=True);out=HERE/'stove_match'/k/'landmarks.json';out.write_text(json.dumps(dict(manual_head_0_native_360px=[active,passive],candidates=facts)))
if __name__=='__main__':
    for k in marks:one(k)
