"""Recover the concave inner face by ray casting individual kettle triangles at each height."""
from handle import *
import open3d as o
def build(k):
    c=load(k);F=c['F'];T=c['T'][c['b']];raw=np.load(c['d']/'tri.npz')['tri'].reshape(-1,3)@T[:3,:3].T+T[:3,3];obj=o.t.geometry.RaycastingScene(nthreads=2);obj.add_triangles(raw.astype('f'),np.arange(len(raw),dtype='uint32').reshape(-1,3))
    dirs=F['dirs'];p=F['centers'][:,None]+dirs[None]*.030;z=np.broadcast_to(F['z'][:,None,None],(*p.shape[:2],1));rr=np.concatenate([p,z,np.broadcast_to(np.c_[-dirs,np.zeros(len(dirs))],(*p.shape[:2],3))],2)
    hit=obj.cast_rays(o.core.Tensor(rr.astype('f')))['t_hit'].numpy();radius=.030-hit
    assert np.isfinite(radius).all() and radius.min()>0 and radius.max()<.030,(radius.min(),radius.max())
    # Replace the convex filled bar only around its straight grip section, retaining the full vessel elsewhere.
    grid=F['grid'].copy();lo,hi=F['lo'],F['hi'];Z,Y,X=grid.shape;xx=np.linspace(lo[0],hi[0],X);yy=np.linspace(lo[1],hi[1],Y);zz=np.linspace(lo[2],hi[2],Z)
    for j,zval in enumerate(F['z']):
        iz=abs(zz-zval).argmin();cen=F['centers'][j];xi=np.where(abs(xx-cen[0])<.027)[0];yi=np.where(abs(yy-cen[1])<.027)[0];x,y=np.meshgrid(xx[xi]-cen[0],yy[yi]-cen[1]);rho=np.hypot(x,y)
        ang=np.arctan2(y,x)%(2*np.pi);rad=np.interp(ang,2*np.pi*np.arange(len(dirs)+1)/len(dirs),np.r_[radius[j],radius[j,0]])
        ix=np.ix_(yi,xi);grid[iz][ix]=np.where(rho<.024,rho-rad,grid[iz][ix])
    np.savez_compressed(here/k/'native.npz',grid=grid,radius=radius)
    print(k,'native radii mm',np.quantile(radius*1000,[0,.5,1]),flush=True)
if __name__=='__main__':
    for k in ['pour_water_left_arm','pour_water_right_arm']:build(k)
