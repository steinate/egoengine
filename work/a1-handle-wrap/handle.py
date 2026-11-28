"""Native Worker skin and registered kettle handle cross sections, in the acquisition frame."""
import sys,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent; run=here.parent; root=run/'a1-all-grasps'
sys.path.extend([str(run/'a1-conveyor-grip'),str(run/'a1-slender-grip')])
from geometry import pad_geometry,unit
from audit import Skin,fk,DIGITS
from scipy.ndimage import map_coordinates
def load(k):
    spec=json.loads((root/'inventory.json').read_text())[k];ev=spec['windows'][0];b=ev['start'];s=ev['side'];h=dict(np.load(run/'human41/output/worker-mocap-prior.npz'));z=dict(np.load(spec['input']['worker']))
    skinfile=run/'a1-slender-grip'/('skin-'+s+'.npz');sk=Skin(skinfile,h,s);palm,pads,area=pad_geometry(h,sk,skinfile,s);names=sk.names
    F=dict(np.load(run/'a1-pour-grip'/k/'feature.npz'))
    native=here/k/'native.npz'
    if native.exists():F.update(dict(np.load(native)))
    d=run/'a1-hoi-quality'/k/'objects/pot'
    T=np.load(d/'field.npz')['T'];tr=np.load(d/'tri.npz')['tri'].reshape(-1,3)[::23]@T[b,:3,:3].T+T[b,:3,3];body=tr[(tr[:,2]>F['z0'])&(tr[:,2]<F['z1'])]
    inward=unit(np.median(body[:,:2],axis=0)-F['center'][:2]);O=T@np.linalg.inv(T[b]);g=fk(z['local'],h['parents'],z['world_transform'])
    js=np.array([[names.index(s+'_'+n+str(i)) for i in (1,2,3)] for n in DIGITS]);wr=names.index(s+'_Hand');dom=sk.bones[sk.coeff[:,:,3].argmax(1)]
    groups=[palm,*pads];mid=[np.flatnonzero(dom==i) for i in js[1:,1]]
    return locals()
def surface(p,F):
    z=p[:,2]*.001;idx=np.searchsorted(F['z'],z).clip(0,len(F['z'])-1);xy=p[:,:2]-F['centers'][idx]*1000
    wall=(xy@F['dirs'].T-F['profile'][idx]*1000).max(1);band=(z>=F['z0']-.001)&(z<=F['z1']+.001)
    if 'section' in F:
        uv=(p[:,:2]*.001-F['section_lo'])/F['pitch'];y,x=uv[:,1],uv[:,0];a=F['section']
        def at(dy,dx):return map_coordinates(a,[idx,y+dy,x+dx],order=1,mode='nearest')
        wall=at(0,0)*1000;grad=np.column_stack([at(0,1)-at(0,-1),at(1,0)-at(-1,0)])
        return wall,band,unit(grad)
    return wall,band,unit(xy)
def gap(p,F):
    lo=F['lo']*1000;hi=F['hi']*1000;shape=np.array(F['grid'].T.shape)-1
    q=(p-lo)/(hi-lo)*shape;c=q.clip(0,shape)
    return map_coordinates(F['grid'].T,c.T,order=1)*1000+np.linalg.norm((q-c)*(hi-lo)/shape,axis=1)
def measure(p,ctx):
    F=ctx['F'];w,band,n=surface(p,F);side=n@ctx['inward'];gr=ctx['groups'];a=ctx['area'];m=(abs(w)<2.5)&band
    outer=gr[0][m[gr[0]]&(side[gr[0]]<-.15)]
    inside=np.concatenate(gr[2:]);inside=inside[m[inside]&(side[inside]>.15)]
    return dict(palm_mm2=float(a[outer].sum()),inner_mm2=float(a[inside].sum()),digits=int(sum(m[t].sum()>=3 for t in gr[1:])),inner_digits=int(sum((m[t]&(side[t]>.15)).sum()>=3 for t in gr[2:])),thumb=int(m[gr[1]].sum()),penetration=max(0,-float(gap(p,F).min())))
