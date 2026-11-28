"""Keep native finger surfaces above the recorded support through approach and closure."""
from cube_screen import *
from scipy.ndimage import maximum_filter1d
import shutil
def run(k,s,source):
 c=Stack(k,s);base=c.out;src=base/source;o=base/'support'/source.replace('/','_');o.mkdir(parents=True,exist_ok=True);c.out=o
 for suf in ['grip.npz','open.npz']:shutil.copy(src/(s+'-'+suf),o)
 x=np.load(src/'worker.npz')['local'].copy();g=fk(x,parents,c.z['world_transform']);f=np.arange(len(x));v=whole_skin(g,c.sk);T=c.O[max(0,c.a-35)];z=(c.obj@T[:3,:3].T+T[:3,3])[:,2].min()
 win=ease((f-c.a+68)/14)*ease((c.b+24-f)/18);pen=np.maximum(0,z+.0018-v[:,:,2].min(1))*win
 lift=smooth(maximum_filter1d(pen,7),1.6,mode='nearest');cl=parents[jids(s)[0]];x[:,cl,:3,3]+=mv(tr(g[:,parents[cl],:3,:3]),lift[:,None]*np.array([0,0,1]))
 g=fk(x,parents,c.z['world_transform']);ii=np.arange(c.a,c.b);near=np.arange(max(c.a-35,0),c.b);p3=whole_skin(g[near],c.sk);q,bad=limits(x,g,s)
 m=dict(input=source,max_lift_mm=float(lift.max()*1000),table_clearance_mm=float((p3[:,:,2].min()-z)*1000),bad=int(bad.sum()),cross=int(hits_all(g,c.sk).sum()),elbow=q['肘横移'],motion=motion(g,x)[s],trials=[])
 for force in [0.,1.0,2.,3.,4.5]:
    r=trial(c,x,force);m['trials'].append(r)
    if r['passed']:break
 print(k,s,m['table_clearance_mm'],m['max_lift_mm'],r['passed'],r['max_carry_rotation_deg'],flush=True);np.savez_compressed(o/'worker.npz',**dict(c.z,local=x));(o/'metrics.json').write_text(json.dumps(m))
if __name__=='__main__':run(*sys.argv[1:])
