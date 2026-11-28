"""Fold unloaded fingertips away from the table through the transient cube roll."""
from cube_screen import *
from scipy.ndimage import maximum_filter1d
import shutil
def run(k,s,choice):
 c=Stack(k,s);base=c.out;src=base/choice;o=base/'support'/'digits';o.mkdir(parents=True,exist_ok=True);c.out=o;W=c.z['world_transform'];ids=c.ids
 for suf in ['grip.npz','open.npz']:shutil.copy(src/(s+'-'+suf),o)
 x=np.load(src/'worker.npz')['local'].copy();g=fk(x,parents,W);T=c.O[c.a-35];z=(c.obj@T[:3,:3].T+T[:3,3])[:,2].min();ff=np.arange(max(0,c.a-52),c.b+1);d=-c.field.query(whole_skin(g[ff],c.sk),ff).min(1)
 sub=c.sk;native=sub.bones[sub.coeff[:,:,3].argmax(1)];conf={}
 for j in [3,4]:
    group=np.isin(native,ids[j]);g=fk(x[ff],parents,W);pos=whole_skin(g,sub)[:,group];h=pos[:,:,2].min(1)-z;pen=smooth(maximum_filter1d(np.clip((.005-h)/.009,0,1),7),2,mode='nearest')
    if not (pen>.02).any():continue
    ii=np.where(pen>.0001)[0];frames=ff[ii];weight=pen[ii];X=x[frames];orig=angles(X,rest,names,s)[:,j-1];D=ids[j];best=None;rng=np.random.default_rng(873+j)
    # Score native FK/skin on the recorded wrist, retaining the MCP spread and flexion cones.
    for angles3 in np.r_[np.zeros((1,3)),rng.uniform([-35,-45,-25],[32,42,32],size=(130,3))]:
        test=X.copy();delta=np.clip(orig+weight[:,None]*angles3,0,[angular['MCP_max'][j-1]-.1,84.5,64.5])-orig;Q=axisrot([0,0,1 if s=='R' else -1],np.deg2rad(delta));test[:,D,:3,:3]=X[:,D,:3,:3]@Q
        G=fk(test,parents,W);v=whole_skin(G,sub)[:,group];depth=np.minimum(0,v[:,:,2].min(1)-z-.0015)*1000;obj=np.minimum(0,c.field.query(v,frames).min(1)*1000+2.5)
        sc=float(np.max(abs(depth))*4+np.sqrt(np.mean(depth**2))*2+max(abs(obj))*.8+np.linalg.norm(angles3)*.012)
        if best and sc>=best[0]:continue
        if hits_all(G,sub).any():continue
        best=sc,test[:,D,:3,:3],angles3
    if best:
        x[frames[:,None],D,:3,:3]=best[1];conf[str(j)]=best[2].tolist()
 G=fk(x,parents,W);vv=whole_skin(G,c.sk)[:,:,2].min(1);win=ease((np.arange(len(x))-c.a+66)/14)*ease((c.b+24-np.arange(len(x)))/18)
 lift=smooth(maximum_filter1d(np.maximum(0,z+.0015-vv)*win,7),1.6,mode='nearest')
 cl=parents[jids(s)[0]];x[:,cl,:3,3]+=mv(tr(G[:,parents[cl],:3,:3]),lift[:,None]*np.array([0,0,1]));G=fk(x,parents,W)
 q,bad=limits(x,G,s);m=dict(input=choice,digit_offsets_deg=conf,table_gap_mm=float((whole_skin(G[ff],c.sk)[:,:,2].min()-z)*1000),residual_shift_mm=float(lift.max()*1000),bad=int(bad.sum()),cross=int(hits_all(G,c.sk).sum()),motion=motion(G,x)[s],trials=[])
 for force in [0.,.8,1.5,2.5,4.]:
    r=trial(c,x,force);m['trials'].append(r)
    if r['passed']:break
 print(m,flush=True);np.savez_compressed(o/'worker.npz',**dict(c.z,local=x));(o/'metrics.json').write_text(json.dumps(m))
if __name__=='__main__':run(*sys.argv[1:])
