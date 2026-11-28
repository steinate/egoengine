"""Rasterize actual horizontal mesh contours, preserving recesses at the inner handle surface."""
from handle import *
from scipy.ndimage import binary_fill_holes,distance_transform_edt,map_coordinates,maximum_filter
def build(k):
    c=load(k);F=c['F'];T=c['T'][c['b']];tri=np.load(c['d']/'tri.npz')['tri']@T[:3,:3].T+T[:3,3];cen=F['center'][:2];low=cen-.032;pitch=.00035;N=185
    tri=tri[(np.linalg.norm(tri[:,:,:2]-cen,axis=2).min(1)<.045)&(tri[:,:,2].max(1)>F['z'][0]-.004)&(tri[:,:,2].min(1)<F['z'][-1]+.004)]
    polys=[];cent=[];targets=[];dirs=F['dirs']
    for z in F['z']:
        subset=tri[(tri[:,:,2].min(1)<z)&(tri[:,:,2].max(1)>=z)];a=subset.reshape(-1,3);b=np.roll(subset,-1,axis=1).reshape(-1,3);hit=(a[:,2]<z)!=(b[:,2]<z);a=a[hit];b=b[hit];xy=(a[:,:2]+(b[:,:2]-a[:,:2])*((z-a[:,2])/(b[:,2]-a[:,2]))[:,None]-low)/pitch
        seg=xy.reshape(-1,2,2);D=np.linalg.norm(seg[:,1]-seg[:,0],axis=-1);steps=max(3,int(np.ceil(D.max()*3)));line=np.rint(seg[:,:1]+(seg[:,1:]-seg[:,:1])*np.linspace(0,1,steps)[None,:,None]).astype(int).reshape(-1,2);im=np.zeros((N,N),bool);line=line[(line>=0).all(1)&(line<N).all(1)];im[line[:,1],line[:,0]]=1
        solid=binary_fill_holes(im);from scipy.ndimage import label
        labels,n=label(solid);near=F['centers'][abs(F['z']-z).argmin()];ii=np.rint((near-low)/pitch).astype(int)
        # Choose the closed component nearest the registered handle centre.
        ids=[j for j in range(1,n+1) if (labels==j).sum()>100]
        j=min(ids,key=lambda j:np.min(np.linalg.norm(np.argwhere(labels==j)-ii[::-1],axis=1)));mask=labels==j;sf=(distance_transform_edt(~mask)-distance_transform_edt(mask))*pitch
        center=F['centers'][abs(F['z']-z).argmin()];bary=(np.argwhere(mask).mean(0)[::-1]*pitch)+low
        # Select surface points by looking from outside toward the bar, allowing a recessed hit behind the centroid.
        dist=np.linspace(.030,-.019,240);rays=center+dirs[:,None]*dist[None,:,None];u=(rays-low)/pitch;ds=map_coordinates(sf,[u[:,:,1],u[:,:,0]],order=1,mode='nearest');first=(ds<=0).argmax(1)
        assert np.all((ds<=0).any(1));rad=dist[first];pts=center+dirs*rad[:,None];targets.append(pts)
        polys.append(sf);cent.append(bary)
    vol=np.array(polys);Fgrid=F['grid'].copy();lo,hi=F['lo'],F['hi'];Z,Y,X=Fgrid.shape;xx=np.linspace(lo[0],hi[0],X);yy=np.linspace(lo[1],hi[1],Y);zz=np.linspace(lo[2],hi[2],Z)
    for j,z in enumerate(F['z']):
        xi=np.where(abs(xx-cen[0])<.026)[0];yi=np.where(abs(yy-cen[1])<.026)[0];x,y=np.meshgrid(xx[xi],yy[yi]);uv=np.stack([y-low[1],x-low[0]])/pitch;ix=np.ix_(yi,xi);iz=abs(zz-z).argmin();sg=map_coordinates(vol[j],uv,order=1);Fgrid[iz][ix]=np.where(np.hypot(x-cen[0],y-cen[1])<.024,sg,Fgrid[iz][ix])
    np.savez_compressed(here/k/'native.npz',grid=Fgrid,section=vol.astype('f'),section_lo=low,pitch=pitch,anchors=np.stack(targets));print(k,flush=True)
if __name__=='__main__':
    for k in ['pour_water_left_arm','pour_water_right_arm']:build(k)
