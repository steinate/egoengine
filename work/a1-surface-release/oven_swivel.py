"""Preserve the wrist target while choosing an elbow swivel with measured clearance for the rendered sleeve."""
from fit_surface import *
from pxr import UsdSkel
# Use identical jacket geometry and bone influences as the independent measurement.
code=(root/'oven_forearm.py').read_text()
before=code.split(' counts=[]')[0].split("z=np.load(root/'smooth'/k/'worker.npz')"); assert len(before)==2
src=run/'a1-contact-refit-v32/smooth/heat_the_food_in_the_microwave/worker.npz'
exec(before[0]+"z=np.load(src)"+before[1])
data=dict(z);x=data['local'].copy();N=len(x);t=np.arange(N)
shoulder,elbow,wrist=[names.index('R_'+n) for n in ('Upperarm','Forearm','Hand')]
axis=unit(g[:,wrist,:3,3]-g[:,shoulder,:3,3]);parent=prior['parents'][shoulder]
def pose(fr,angles,shift=None):
 y=x[fr].copy();gg=g[fr]
 if shift is not None:
    reach(y,gg,'R',shift,gg[:,wrist,:3,:3]);gg=fk(y,prior['parents'],data['world_transform']);axis_here=unit(gg[:,wrist,:3,3]-gg[:,shoulder,:3,3])
 else:axis_here=axis[fr]
 Q=Rotation.from_rotvec(axis_here*np.deg2rad(angles)[:,None]).as_matrix()
 U=Q@gg[:,shoulder,:3,:3];F=Q@gg[:,elbow,:3,:3]
 y[:,shoulder,:3,:3]=gg[:,parent,:3,:3].transpose(0,2,1)@U
 y[:,elbow,:3,:3]=U.transpose(0,2,1)@F
 y[:,wrist,:3,:3]=F.transpose(0,2,1)@gg[:,wrist,:3,:3]
 return y
def hits(y,fr):
 G=fk(y,prior['parents'],data['world_transform']);mat=G[:,jj[ix]]
 world=(((mat[:,:,:,:3,:3]@loc[ix][None,:,:,:,None])[...,0]+mat[:,:,:,:3,3])*w[ix][None,:,:,None]).sum(2)
 pts=world@H[fr,:3,:3].transpose(0,2,1)+H[fr,None,:3,3];counts=[]
 for v in pts:
    ds=sc.compute_distance(tensor(v),nthreads=1).numpy();ed=eds[ds[eds].min(1)<.035]
    counts.append(raycross(sc,v,ed) if len(ed) else 0)
 return np.array(counts)
window=np.clip((t-177)/38,0,1)*np.clip((309-t)/32,0,1);window=window**2*(3-2*window)
probes=np.unique(np.r_[np.arange(196,299,4),224,260,269]);rank=[]
for angle in np.arange(-120,121,4):
 y=pose(probes,angle*window[probes]);v=hits(y,probes);cost=1000*(v>=4).sum()+3*v.sum()+abs(angle)*.12
 rank.append((cost,angle))
full=np.arange(150,330);best=None
for _,angle in sorted(rank)[:18]:
 y=pose(full,angle*window[full]);v=hits(y,full);cost=1000*(v>=4).sum()+v.sum()+abs(angle)*.12
 if best is None or cost<best[0]:best=(cost,angle,v.tolist())
 if not np.any(v>=4):break
cost,angle,v=best;y=x.copy();take=np.flatnonzero(window>0);y[take]=pose(take,angle*window[take]);recipe={'elbow_swivel_deg':int(angle),'interval':[177,309],'remaining_crossings':runs(np.array(v)>=4,full,4),'grid':sorted(rank)[:3]}
recipe['grid']=[[float(c),int(a)] for c,a in recipe['grid']]
write_task(r,src,read(src.with_name('config.json')),data,y,np.load(m['worker'])['local'],[recipe],{'right_swivel_degrees':angle*window});print(recipe)
