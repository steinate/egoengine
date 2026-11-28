"""Plan an articulated, collision-checked pregrasp and postgrasp in the native hand."""
import sys
keys=[v for v in sys.argv[1:] if v.startswith('pour_water')]
from bake import *
from scipy.interpolate import PchipInterpolator
def path(k):
    c=context(k);d=folder/v/k;cfg=read(d/'config.json');z=dict(np.load(d/'worker.npz'));x=z['local'];gg=fk(x,prior['parents'],z['world_transform']);js=c['js'];sk=c['sk'];s=c['s'];flat=js.ravel();rng=np.random.default_rng(472);settings=[]
    for l,r in [(c['b']-49,c['b']),(c['ev']['end_exclusive']-1,min(len(x)-1,c['ev']['end_exclusive']+41))]:
        f=np.arange(l,r+1);source=x[l,flat,:3,:3];dest=x[r,flat,:3,:3];mid=prior['rest'][flat,:3,:3].copy()
        def build(q):
            y=np.repeat(x[l:l+1],len(q),axis=0);y[:,flat,:3,:3]=q;return fk(y,prior['parents'],z['world_transform'])
        def spread(p,ang):
            u=p.copy();g=build(u[None])[0];pp=sk.points(g);fing=np.stack([pp[a].mean(0) for a in sk.tip]);lat=unit(fing[4]-fing[1]);pal=unit(np.cross(fing[2]-g[c['wr'],:3,3]*1000,lat))
            for i,ds in enumerate(js):
                ray=unit(fing[i]-g[ds[0],:3,3]*1000);direct=lat*ang[i]
                if i==0:direct+=pal*ang[5]
                axis=np.cross(ray,direct);world=R.from_rotvec(axis).as_matrix()@g[ds[0],:3,:3];u[i*3]=g[prior['parents'][ds[0]],:3,:3].T@world
            return u
        def interp(points,frames):
            seq=np.array(points);knots=np.linspace(0,1,len(seq));i=np.searchsorted(knots[1:-1],frames);alpha=(frames-knots[i])/(knots[i+1]-knots[i])
            return mix(seq[i].reshape(-1,3,3),seq[i+1].reshape(-1,3,3),np.repeat(ease(alpha),15)).reshape(-1,15,3,3)
        def collisions(q):
            mats=build(q)
            for m in mats:
                if crossings(sk.points(m),sk,m,s):return True
            return False
        candidates=[[source,dest]]
        for trial in range(720):
            mag=.18+rng.random()*.65;ang=np.array([-1,-.85,-.2,.35,1,0])*mag
            ang[0]*=rng.uniform(.3,1.6);ang[5]=rng.uniform(-.9,.9)
            choice=trial%4
            if choice==0:points=[source,spread(mid,ang),dest]
            if choice==1:points=[source,spread(source,ang),spread(dest,ang),dest]
            if choice==2:points=[source,spread(mid,ang),spread(dest,ang),dest]
            if choice==3:points=[source,spread(source,ang),spread(mid,ang),dest]
            candidates.append(points)
        chosen=None
        for i,points in enumerate(candidates):
            q=interp(points,np.linspace(0,1,len(f)));check=q[1:-1]
            if collisions(check[::4]) or collisions(check):continue
            actual=x[f].copy();actual[:,flat,:3,:3]=q;ag=fk(actual,prior['parents'],z['world_transform'])
            if any(crossings(sk.points(m),sk,m,s) for m in ag):continue
            angles=R.from_matrix((prior['rest'][flat,:3,:3].transpose(0,2,1)@q).reshape(-1,3,3)).magnitude().reshape(len(f),15)
            if np.any(np.rad2deg(angles)>np.array([limits(names[j])[0] for j in flat])+1):continue
            chosen=i;x[f]=actual;settings.append(dict(start=l,end=r,waypoints=np.array(points).tolist(),candidate=i));break
        print(k,l,r,'chosen',chosen,flush=True)
        assert chosen is not None
    cfg['clearance_path']=settings
    # Keep the fingertip contact normal continuous through the last two held frames.
    e=c['ev']['end_exclusive'];j=js[0,0];ff=np.arange(e-12,e+11);orig=x[ff,j,:3,:3].copy();wt=ease(np.minimum((ff-e+12)/7,(e+10-ff)/8)).clip(0,1)
    geo=Geometry(run,dict(specs[k]['input'],key=k));get=target_for(geo,c['ev'],z)
    for deg in [0,.5,1.,2.,3.,5.,8.]:
        found=False
        for ax in (np.r_[np.eye(3),-np.eye(3),unit(np.array([[1,1,0],[-1,1,0],[0,1,1],[0,-1,1]]))]):
            x[ff,j,:3,:3]=orig@R.from_rotvec(np.deg2rad(deg)*wt[:,None]*ax).as_matrix();ag=fk(x[ff],prior['parents'],z['world_transform'])
            if all(not crossings(sk.points(m),sk,m,s) and (f>=e or contact(sk.points(m),sk,*get(f),'opposition')[0]) for f,m in zip(ff,ag)):
                found=True;cfg['release_thumb_contact']=[deg,ax.tolist()];break
        if found:break
    if not found:x[ff,j,:3,:3]=orig
    print('release',found,cfg.get('release_thumb_contact'),flush=True)
    np.savez_compressed(d/'worker.npz',**dict(z,local=x));cfg['worker_sha256']=sha(d/'worker.npz');(d/'config.json').write_text(json.dumps(cfg))
for k in keys:path(k)
