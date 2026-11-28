"""Find the handle opening of an upright vessel from its metric CAD triangles."""
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

def handle_sector(tri,up):
    up=up/np.linalg.norm(up)
    h=np.cross(up,np.eye(3)[np.argmin(abs(up))]);h/=np.linalg.norm(h)
    side=np.cross(up,h);z=tri@up
    opts=[]
    for theta in np.linspace(0,np.pi,18,endpoint=False):
        radial=np.cos(theta)*h+np.sin(theta)*side
        r=tri@radial
        uv=np.stack([r,z],axis=-1)
        pitch=max(.0006,np.ptp(uv.reshape(-1,2),axis=0).max()/300)
        lo=uv.reshape(-1,2).min(0)-3*pitch
        ij=np.rint((uv-lo)/pitch).astype(int)
        im=Image.new('1',tuple(ij.reshape(-1,2).max(0)+5))
        brush=ImageDraw.Draw(im)
        for poly in ij.reshape(-1,6):brush.polygon(tuple(map(int,poly)),fill=1)
        mask=np.asarray(im);holes,n=ndimage.label(ndimage.binary_fill_holes(mask)&~mask)
        for j in range(1,n+1):
            dist=ndimage.distance_transform_edt(holes==j);i=np.unravel_index(np.argmax(dist),dist.shape)
            radius=dist[i]*pitch;center=lo+np.array(i[::-1])*pitch
            sign=np.sign(center[0]-np.median(r))
            if radius<.0035 or abs(center[0]-np.median(r))<.23*np.ptp(r):continue
            opts.append((radius,radial*sign,center*np.array([sign,1.])))
    if not opts:raise ValueError('Original CAD has no measurable handle aperture')
    return max(opts,key=lambda x:x[0])

def handle_targets(tri,x,n,up,pads):
    radius,radial,center=handle_sector(tri,up)
    side=np.cross(up,radial);r=x@radial;z=x@up
    sector=(r>center[0])&(abs(z-center[1])<.9*radius)
    if np.count_nonzero(sector)<12:raise ValueError('Handle middle is undersampled')
    pm=np.median(x[sector]@side);depth=x@side-pm
    # Middle of the vertical bridge. Finger pad targets stay clear of the attachments.
    sign=np.sign((pads[1]-pads[2])@up) or 1.
    s=np.sign((pads[0]-pads[1])@side) or 1.
    extreme=np.quantile(r[sector],[.03,.97]);rad=extreme.mean()
    targets=[];normals=[]
    for nr,dy in ((radial,.12),(-radial,.50),(-radial,-.59)):
        zz=center[1]+sign*radius*dy
        ideal=(extreme[1] if nr@radial>0 else extreme[0])*radial+zz*up+pm*side
        candidates=(r>=center[0])&(abs(z-zz)<max(.003,.4*radius))&(abs(n@nr)>.45)
        ii=np.flatnonzero(candidates)
        if not len(ii):raise ValueError('Missing inner or outer handle surface')
        idx=ii[np.argmin(np.linalg.norm(x[ii]-ideal,axis=1))]
        targets.append(x[idx]);normals.append(n[idx]*np.sign(n[idx]@nr))
    return np.array(targets),np.array(normals),[0,1,2],dict(radial=radial,gate_r=center[0],gate_z=center[1],half_z=max(.007,1.4*radius),opening_radius_m=radius)
