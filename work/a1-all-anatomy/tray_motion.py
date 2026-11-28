"""Merge both bounded arm solves through a shared chest translation and test the full final lift."""
from tray_lift import *
def side(c,cf):
    x0=c.z['local'].astype(float);x=solve_arm(c,x0.copy(),cf);seg=slice(c.a-72,None);g=fk(x,parents,c.z['world_transform']);cross=hits_all(g,c.sk)
    if cross[seg].any():
        # Sample collision-free opening spans, including alternative thumb timing on approach.
        f=np.arange(len(x));closed=cf['shape'];orig=x0[:,c.ids,:3,:3];ids=c.ids;start=c.a-72
        for spread in [0,5,10]:
         for off in [-14,0,14,25,-25]:
            opened=closed.copy();opened[1:]=closed[1:]@axisrot([0,0,c.sign],np.deg2rad(-np.minimum(angles_from(cf),[spread,spread,spread])))
            pre=qslerp(np.broadcast_to(opened,(len(f),*opened.shape)),closed,ease((f-c.a+25)/22)[:,None,None,None])
            w=ease((f-start)/50);thumb=ease((f-start-max(0,off))/(50+min(0,off)));other=ease((f-start+min(0,off))/(50-max(0,off)))
            wv=np.stack([thumb,other,other,other,other],1);x[:,ids,:3,:3]=qslerp(orig,pre,wv[:,:,None,None])
            if not hits_all(fk(x[seg],parents,c.z['world_transform']),c.sk).any():return x
    return x
def combine(c,ls,rs):
    x=c.z['local'].astype(float);W=c.z['world_transform'];G=fk(x,parents,W);shifts=[x1[:,0,:3,3]-x[:,0,:3,3] for x1 in [ls,rs]];mean=np.mean(shifts,axis=0);x[:,0,:3,3]+=mean
    for s,y,d in zip('LR',(ls,rs),shifts):
        u,e,w=jids(s);cl=parents[u];x[:,cl,:3,3]=y[:,cl,:3,3]+mv(tr(G[:,parents[cl],:3,:3]),(d-mean)@W[:3,:3].T)
        idx=[u,e,w,*finger_bones(s).ravel()];x[:,idx,:3,:3]=y[:,idx,:3,:3]
    x[:c.a-72]=c.z['local'][:c.a-72];return x.astype(c.z['local'].dtype)
def build(k):
    c=Tray(k,'L');options={};base=c.z['local'];W=c.z['world_transform'];g0=fk(base,parents,W);ff=np.arange(c.a,c.b)
    for s in 'LR':
        c=Tray(k,s);options[s]=[]
        for p in sorted(c.out.glob(s+'-best*.npz')):
            cf=dict(np.load(p));y=side(c,cf);g=fk(y,parents,W);lim,bad=limits(y,g,s);cross=hits_all(g,c.sk);dis=g[ff,jids(s)[0],:3,3]-g0[ff,jids(s)[0],:3,3]
            sc=10000*(bool(bad.any())+bool(cross.any()))+np.linalg.norm(dis.mean(0))*95+lim['肘横移']['max']+float(cf['depth'])
            print(k,s,p.stem,'bad',bad.sum(),'cross',np.count_nonzero(cross),'shoulder',dis.mean(0).round(2),'score',round(sc,1),flush=True)
            options[s].append((sc,p.name,y,dis.mean(0)))
    choices=sorted([(l[0]+r[0]+130*np.linalg.norm(l[3]-r[3]),l,r) for l in options['L'] for r in options['R']],key=lambda t:t[0]);best=None
    for _,l,r in choices:
        x=combine(c,l[2],r[2]);g=fk(x,parents,W);bad=sum(int(limits(x,g,s)[1].sum())+int(np.count_nonzero(hits_all(g,skins[s]))) for s in 'LR')
        if bad or paired(g).any():continue
        geo,cargo=scene(c,x)
        for force in [1.5,3.,.5,4.8]:
            t=trial(c,geo,cargo,force);score=t['tray']['max_carry_error_mm']+.6*t['tray']['max_carry_rotation_deg']+max(v['max_position_error_mm'] for v in t['cargo'].values())
            if best is None or (not t['passed'],score)<best[:2]:
                best=(not t['passed'],score);np.savez_compressed(c.out/'worker.npz',**dict(c.z,local=x));(c.out/'selection.json').write_text(json.dumps(dict(L=l[1],R=r[1],positive=t,negative=trial(c,geo,cargo,force,True))))
            print('TEST',l[1],r[1],force,t['passed'],t['tray']['object_rise_mm'],round(score),flush=True)
            if t['passed']:return
    if best is None:raise RuntimeError('No collision-free hand pair')
if __name__=='__main__':build(sys.argv[1])
