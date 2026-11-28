"""Refine native fingertip flexion to preload opposed patches, then export each exact motion for a passive trial."""
from qualification import *
from lock import R,ease,realize
from passive_probe import export
from scipy.optimize import lsq_linear
import os
def prepare(k,v):
    src=worker_path(k,v)
    if not src.exists():return
    row=specs[k];e=row['windows'][0];s=e['side'][0].upper();z=dict(np.load(src));ori=z['local'];n=len(ori);fr=np.arange(n)
    a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));f=(a+b)//2;g=fk(ori,prior['parents'],z['world_transform']);sk=skins[s];w=names.index(s+'_Hand');W=g[:,w];geo=Geometry(run,dict(row['input'],key=k));target=target_for(geo,e,z);sc,M=target(f);tgt=M@W[f];G=g[f];P=sk.points(G)
    def jac(d):
        tip=sk.tip[d];local=P[tip]*.001@M[:3,:3].T+M[:3,3];r=sc.compute_closest_points(tensor(local),nthreads=1)
        near=r['points'].numpy();nr=r['primitive_normals'].numpy();diff=local-near;dist=np.linalg.norm(diff,axis=1);order=dist.argsort()[:8];pos=near[order].mean(0);normal=unit((nr*np.where((diff*nr).sum(1,keepdims=True)<0,-1,1))[order].mean(0))
        if dist[order].mean()>.006 or np.linalg.norm(normal)<.95:return
        ids=tip[order];angles=[(names.index(s+'_'+DIGITS[d]+'1'),0),(names.index(s+'_'+DIGITS[d]+'1'),2),(names.index(s+'_'+DIGITS[d]+'2'),2),(names.index(s+'_'+DIGITS[d]+'3'),2)]
        eps=.006;cols=[]
        for j,axis in angles:
            xx=ori[f:f+1].copy();ax=np.eye(3)[axis]*eps;xx[:,j,:3,:3]=xx[:,j,:3,:3]@R.from_rotvec(ax).as_matrix()
            moved=sk.points(fk(xx,prior['parents'],z['world_transform'])[0]);dx=(moved[ids].mean(0)-P[ids].mean(0))@M[:3,:3].T
            cols.append(dx/eps)
        return angles,np.stack(cols,1),normal,float(np.mean((diff[order]@normal)*1000))
    jacobians={i:r for i in range(5) if (r:=jac(i)) is not None}
    for pressure in (.4,1.,1.8,2.8):
        for retreat in (0.,.020,.040):
            tag=f'pressure-{int(pressure*10)}-{int(retreat*1000)}';d=folder/tag/k;d.mkdir(exist_ok=True,parents=True)
            if not (d/'config.json').exists():
                x=ori.copy();ws=ease((fr-a+6)/6)*ease((b+6-fr)/7);recipe={}
                for digit,(ja,J,nr,gap) in jacobians.items():
                    target_mm=-nr*(pressure+gap);sol=lsq_linear(np.r_[J,2*np.eye(4)],np.r_[target_mm,np.zeros(4)],bounds=(-.15,.15)).x
                    for val,(joint,axis) in zip(sol,ja):x[:,joint,:3,:3]=x[:,joint,:3,:3]@R.from_rotvec(ws[:,None]*np.eye(3)[axis]*val).as_matrix()
                    recipe[digit]=sol.tolist()
                if retreat:
                    G0=g[a];center=np.mean([sk.points(G0)[ix].mean(0) for ix in sk.tip[:3]],axis=0)*.001
                    exterior=unit(G0[w,:3,3]-center);exterior=unit(exterior+[0,0,.3]);weight=ease((fr-a+55)/18)*(1-ease((fr-a+13)/13));wn=W.copy();wn[:,:3,3]+=weight[:,None]*retreat*exterior;realize(x,g,s,wn)
                np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=v,source_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),target_compression_mm=pressure,approach_m=retreat,digit_corrections_rad=recipe)))
            os.environ.update(GRIP_VARIANT=tag,GRIP_MOTION=str(d/'worker.npz'),GRIP_OUTPUT=str(HERE/'pressure'/tag));export(k,None)
            print(tag,k,flush=True)
if __name__=='__main__':
    for k,v in [('hang_the_cup_on_rack_left_arm','overnight_patch'),('insert_the_markpen_in_penholder_left_arm','overnight_contact'),('insert_the_flower_in_vase_left_arm','overnight_material')]:
        try:prepare(k,v)
        except Exception:traceback.print_exc()
