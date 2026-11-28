"""Measure the exact baked motion, including contact onset and relative movement."""
from passive import *
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(work/'a1-conveyor-grip'))
from geometry import field_data,pad_geometry,unit
def measure_path(p):
    z=np.load(p/'worker.npz');cfg=json.loads((p/'config.json').read_text());h=np.load(A/'a1-renderpeople-sample/prior.npz')
    src=A/'a1-all-grasps/poses/published'/key/'worker.npz'
    base=np.load(src);assert all(np.array_equal(z[n],base[n]) for n in z.files if n!='local')
    assert np.array_equal(z['local'][...,:3,3],base['local'][...,:3,3])
    names=[s.split('/')[-1] for s in h['names']]
    g0=fk(base['local'],h['parents'],base['world_transform']);g=fk(z['local'],h['parents'],z['world_transform']);result={}
    for ev in cfg['slice_pinch']['events']:
        side=ev['side'];obj=ev['object'];b=ev['contact_frame'];skpath=A/'a1-slender-grip/a1-slender-grip'/('skin-'+side+'.npz');sk=Skin(skpath,h,side);_,pads,_=pad_geometry(h,sk,skpath,side);sg=np.array(ev['thumb_face_normal'])
        d=A/'a1-conveyor-grip/a1-hoi-quality'/key/'objects';T,sd=field_data(d/obj/'field.npz');S,ss=field_data(d/('cheese_plate_0' if side=='R' else 'bread_shelf_0')/'field.npz')
        basepts=sk.points(g0[b+12])
        for i,ids in enumerate(pads):
            ax=unit(basepts[sk.tip[i]].mean(0)-g0[b+12,names.index(side+'_'+DIGITS[i]+'3'),:3,3]*1000);vals=basepts[ids]@ax;pads[i]=ids[vals>=np.percentile(vals,42)]
        result[obj]={}
        for lab,gs,joints in [('old',g0,base['local']),('final',g,z['local'])]:
            counts=[];sup=[];depth=[];wrist=names.index(side+'_Hand')
            for f in range(b-65,len(gs)):
                pnts=sk.points(gs[f]);coords=(pnts-T[f,:3,3]*1000)@T[f,:3,:3];ds=sd(coords);depth.append(max(0,-ds.min()));sup.append(max(0,-ss((pnts-S[f,:3,3]*1000)@S[f,:3,:3]).min()))
                if f<b:continue
                pp=[]
                for i,ids in enumerate(pads):
                    near=ids[abs(ds[ids])<=3.5];q=coords[near];normal=(sd(q+.7*sg)-sd(q-.7*sg))/1.4 if len(q) else np.array([])
                    q=q[normal*(1 if i==0 else -1)>.35];pp.append(bool(len(q)>=3 and np.ptp(q,axis=0).max()>1.5))
                counts.append(pp)
            ang=np.rad2deg(Rotation.from_matrix(joints[:-1,wrist,:3,:3].transpose(0,2,1)@joints[1:,wrist,:3,:3]).magnitude())
            result[obj][lab]=dict(hold=len(counts),five_pad_frames=int(np.all(counts,axis=1).sum()),each_pad=np.sum(counts,axis=0).tolist(),peak_field_depth_mm=round(max(depth),2),peak_hold_field_depth_mm=round(max(depth[65:]),2),max_support_penetration_mm=round(max(sup),2),contact_peak_wrist_deg_frame=round(float(ang[b-10:b+16].max()),2))
    (p/'final_measurements.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':measure_path(Path(sys.argv[1]))
