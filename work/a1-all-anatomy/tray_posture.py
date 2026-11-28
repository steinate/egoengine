"""Set shoulder spacing around the shared torso while keeping the two loaded hands fixed in world space."""
from tray_motion import *
from cube_release import settle_girdle
def posture(c,x):
 W=c.z['world_transform'];G=fk(x,parents,W);base=c.z['local'];G0=fk(base,parents,W);w=ease((np.arange(len(x))-c.a+69)/48);ii=np.flatnonzero(w>0);b=w[ii];g=G[ii];n=len(ii);old=G0[ii];y=x.copy()
 us=[jids(s)[0] for s in 'LR'];center=(g[:,us[0],:3,3]+g[:,us[1],:3,3])*.5;width=old[:,us[1],:3,3]-old[:,us[0],:3,3];shifts=[]
 for i,s in enumerate('LR'):
    u,e,h=jids(s);cl=parents[u];hand=g[:,h,:3,:3];pos=g[:,h,:3,3];desired=center+width*(i-.5);rollaxis=unit(rest[h,:3,3])
    def parts(p):
        bend,roll,flex,dev=np.deg2rad(p.T);el=rest[e,:3,:3]@axisrot([1,0,0],bend)@axisrot(rollaxis,roll);wr=rest[h,:3,:3]@axisrot([0,0,1],flex)@axisrot([1,0,0],dev);U=hand@tr(wr)@tr(el);E=pos-mv(U@el,rest[h,:3,3]);Sh=E-mv(U,rest[e,:3,3]);return U,el,wr,E,Sh
    sign=2*i-1
    def cost(p):
        U,el,wr,E,S=parts(p);return np.c_[(S-desired)*[65,18,18],np.minimum(sign*(E[:,0]-S[:,0])+.004,0)*16,(p-[85,0,0,0])*[.001,.001,.001,.001],np.maximum(0,E[:,2]-S[:,2]+.055)*7]
    p=np.repeat([[86.,10,0,0]],n,0)
    for _ in range(60):
        v=cost(p);J=np.stack([(cost(p+t*.05)-v)/.05 for t in np.eye(4)],2);dp=np.linalg.solve(tr(J)@J+.0001*np.eye(4),-tr(J)@v[:,:,None])[:,:,0]
        p=np.clip(p+dp.clip(-5,5),[30.5,-49.5,-29.5,-14.5],[129.5,49.5,29.5,14.5]);p=smooth(p,1.1,axis=0,mode='nearest')
    U,el,wr,E,S=parts(smooth(p,3.,axis=0,mode='nearest'))
    for j,Q in [(u,tr(g[:,cl,:3,:3])@U),(e,el),(h,wr)]:
        y[ii,j,:3,:3]=qslerp(x[ii,j,:3,:3],Q,b[:,None])
    changed=fk(y[ii],parents,W);diff=np.zeros((len(x),3));diff[ii]=(pos-changed[:,h,:3,3]);shifts.append(diff)
 mean=np.mean(shifts,axis=0);y[:,0,:3,3]+=mean@W[:3,:3]
 for s,d in zip('LR',shifts):
    cl=parents[jids(s)[0]];y[:,cl,:3,3]+=mv(tr(G[:,parents[cl],:3,:3]),d-mean)
 # Correct residual high-frequency torso-relative elbow travel only during the tray segment.
 return y
def run(k):
 c=Tray(k,'L');o=c.out;src=o/'optimized.npz' if (o/'optimized.npz').exists() else o/'pre-search.npz';rec=read(o/('solution.json' if src.stem=='optimized' else 'pre-search.json'));x=np.load(src)['local'];y=posture(c,x).astype(x.dtype);G=fk(y,parents,c.z['world_transform']);z0=c.z['local']
 for s in 'LR':
    q,b=limits(y,G,s);print(k,s,'bad',b.sum(),'cross',np.count_nonzero(hits_all(G,skins[s])),'elbow',q['肘横移'],'rates',round(max(peakrot(y[:,h,:3,:3]) for h in jids(s)),2),'wr',motion(G,y)[s],flush=True);assert not b.any() and not hits_all(G,skins[s]).any()
 assert np.array_equal(y[:c.a-72],z0[:c.a-72]);width=np.linalg.norm(G[c.a:,jids('R')[0],:3,3]-G[c.a:,jids('L')[0],:3,3],axis=1);m,parts=scene(c,y);p=rec['positive']['preload_N'];r=trial(c,m,parts,p);print('width',width.min(),width.max(),'load',r,flush=True)
 np.savez_compressed(o/'final.npz',**dict(c.z,local=y));(o/'final.json').write_text(json.dumps(dict(rec,positive=r,negative=trial(c,m,parts,p,True),shoulder_span_m=[float(width.min()),float(width.max())])))
if __name__=='__main__':run(sys.argv[1])
