from kettle_wrap import *
def export(side):
    c=Kettle(side);F=c.feature;s=c.s;sk=c.sk;ids=c.ids;g=fk(c.template['local'][c.a:c.a+1],parents,c.template['world_transform'])[0];w=c.w
    P=c.local_mm(g,c.a);angle=c.normals@c.inward
    anchors=[];sign=np.sign(P[c.groups[2],2].mean()-P[c.groups[-1],2].mean())
    for j,gp in enumerate(c.groups):
        mask=angle<-.20 if j==0 else angle>.22 if j>=2 else np.ones(len(angle),bool)
        if j>=2:mask&=abs(c.points[:,2]-c.center[2]-sign*[19,6,-7,-20][j-2])<6
        pt=c.points[mask];d,ii=cKDTree(pt).query(P[gp]);a=pt[ii[np.argsort(d)[:7]]].mean(0);anchors.append(pt[np.linalg.norm(pt-a,axis=1).argmin()])
    part=[];gn=fk(rest[None],parents,np.eye(4))[0];v=sk.points(gn)
    for j,idx in enumerate(sk.digit):
        ax=unit((v[sk.tip[j]].mean(0)-gn[ids[j,0],:3,3]*1000)[None])[0]
        part.extend(np.array_split(idx[np.argsort(v[idx]@ax)],8))
    groups=np.array([np.resize(h,max(map(len,c.groups))) for h in c.groups])
    chains=np.array([np.resize(h,max(map(len,part))) for h in part])
    samples=[np.load(c.out/('fit-'+str(i)+'.npz'))['parameters'] for i in range(3)]
    pose=np.linalg.inv(c.O[c.a])@g[w]
    np.savez_compressed(c.out/'solver-input.npz',pose=pose,station=(np.linalg.inv(g[w])@g)[sk.bones],coef=sk.coef,rest=rest[ids],bones=sk.bones,ids=ids,groups=groups,chains=chains,grid=F['grid'],lo=F['lo'],hi=F['hi'],anchors=anchors,points=c.points,normal=c.normals,inward=c.inward,center=c.center,sign=sign,seeds=samples)
if __name__=='__main__':export(sys.argv[1])
