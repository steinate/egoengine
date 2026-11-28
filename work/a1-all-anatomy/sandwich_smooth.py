"""Use the holding patches as pivots while redistributing sudden rotations through the arm."""
from sandwich_pinch import *
def refine_path(raw,sigma):
    x=raw.copy();N=len(x);root=np.flatnonzero(parents<0)[0]
    rawG=fk(raw,parents,world)
    f=np.arange(N)
    def denoise(Q,s):
        primary=signsafe(Q,sigma)
        for a,b,span,sig in ([(651,727,18,19)] if s=='L' else [(352,414,20,14),(460,501,16,2.8)] if s=='R' else []):
            weight=ease((f-a+span)/span)*ease((b+span-f)/span)
            primary=qslerp(primary,signsafe(Q,sig),weight[:,None])
        return primary
    for s in 'LR':
        for j in jids(s):
            x[:,j,:3,:3]=denoise(raw[:,j,:3,:3],s)
    x[:,root,:3,:3]=signsafe(raw[:,root,:3,:3],sigma)
    x[:,root,:3,3]=smooth(raw[:,root,:3,3],sigma,axis=0,mode='nearest')
    new=fk(x,parents,world);deltas={};weights={}
    for j,e in enumerate(row['events']):
        s=e['side'];f=e['start'];sk=skins[s];D=np.load(out/(s+'.npz'));sample=D['indices']
        w=jids(s)[2];v=whole_skin(rawG[f:f+1],sk)[0,sample];relative=(v-rawG[f,w,:3,3])@rawG[f,w,:3,:3]
        M=D['M'];target=fields[j].T@(M@np.r_[relative.mean(0),1]);got=np.mean(whole_skin(new,sk)[:,sample],axis=1)
        weight=ease((np.arange(N)-f+40)/40)
        deltas[s]=(target[:,:3]-got)*weight[:,None];weights[s]=weight**10
    total=weights['L']+weights['R']
    ofs=sum(weights[s][:,None]*deltas[s] for s in 'LR')/np.maximum(total,1e-9)[:,None]
    x[:,root,:3,3]+=ofs@world[:3,:3]
    # Correct the remaining radial errors using a shared stance translation. Swing each shoulder
    # by the shortest arc to restore the pad centroid without changing the fitted finger shape.
    for _ in range(3):
        g=fk(x,parents,world);rays=[];errs=[];tips={};goals={}
        for j,e in enumerate(row['events']):
            s=e['side'];u,el,w=jids(s);f=e['start'];sk=skins[s];D=np.load(out/(s+'.npz'));sample=D['indices']
            relative=(whole_skin(rawG[f:f+1],sk)[0,sample].mean(0)-rawG[f,w,:3,3])@rawG[f,w,:3,:3]
            target=(fields[j].T@(D['M']@np.r_[relative,1]))[:,:3]
            got=whole_skin(g,sk)[:,sample].mean(1);tips[s]=got;goals[s]=got+(target-got)*weights[s][:,None]
            ray=goals[s]-g[:,u,:3,3];rays.append(unit(ray)*weights[s][:,None])
            errs.append((np.linalg.norm(ray,axis=1)-np.linalg.norm(got-g[:,u,:3,3],axis=1))*weights[s])
        J=np.stack(rays,1);delta=(tr(J)@np.linalg.solve(J@tr(J)+np.eye(2)*.02,np.stack(errs,1)[:,:,None]))[:,:,0]
        x[:,root,:3,3]+=delta@world[:3,:3]
        for s in 'LR':
            u=jids(s)[0];v=unit(tips[s]-g[:,u,:3,3]);t=unit(goals[s]-g[:,u,:3,3]-delta);axis=np.cross(v,t)
            rot=axisrot(unit(axis),np.arctan2(np.linalg.norm(axis,axis=1),(v*t).sum(1))*weights[s])
            x[:,u,:3,:3]=tr(g[:,parents[u],:3,:3])@rot@g[:,u,:3,:3]
    return x
if __name__=='__main__':
    raw=follow_patches();audit_save(refine_path(raw,float(sys.argv[1])))
