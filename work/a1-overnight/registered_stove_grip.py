"""Regrasp the two flat faces of the raised metal gas control using the actual active CAD."""
from handle_ik import *
from knob_skin import measure
from knob_dynamics import rig
from mesh_parts import surface_samples
import knob_dynamics,handle_ik,mesh_parts
from render_queue import render
V='overnight_matched_stove'
def bind(k):
    d=HERE/'registered_scene'/k;reg=np.load(d/'registration.npz');tri,T=reg['tri'],reg['T'];info=dict(stage=str(d/'replay.usda'),original=str(d));specs[k]['input'].update(info)
    tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));M=np.linalg.inv(T)
    old=Geometry.get
    def assigned(self,e):
        if self.m['key']==k and self.m['stage']==info['stage']:return tree,M
        return old(self,e)
    Geometry.get=assigned
    for mod in (mesh_parts,handle_ik,knob_dynamics):
        origin=mod.extract
        def read_tri(key,j,other=origin):
            if key==k:return tri,T
            return other(key,j)
        mod.extract=read_tri
    return tri,T,info
def run_task(k,visible=False):
    tri,T,info=bind(k);e=specs[k]['windows'][0];s=e['side'][0].upper();pa='overnight_knob_idle' if s=='R' else 'overnight_knob_balanced';variant='overnight_side_knob' if visible else V;pa=('overnight_visible_stove' if visible else pa);src=worker_path(k,pa);z=dict(np.load(src));x=z['local'];g=fk(x,prior['parents'],z['world_transform']);p,n=surface_samples(tri,90000);up=unit(T[0,2,:3]);h=p@up;hi=h.max();lo=h.min();top=p[h>hi-.25*(hi-lo)];center=top.mean(0);proj=top-center;flat=proj-(proj@up)[:,None]*up;vals,basis=np.linalg.eigh(flat.T@flat);long=basis[:,-1];normal=unit(np.cross(up,long));geo=rig(k);opts=[]
    a,b=e['start'],e['end_exclusive'];sample=np.unique(np.linspace(a,b-1,15,dtype=int));sk=skins[s];w=names.index(s+'_Hand');mat=geo[-2]
    cam=np.load(run/'a1-camera-release/published'/k/specs[k]['view']/'extrinsics.npz');C=np.broadcast_to(cam['T_world_from_camera_usd'],(len(x),4,4))[:,:3,3];mid=(a+b)//2;eye_vec=unit((C[mid]-T[mid,:3,3])@T[mid,:3,:3]-center)
    from knob_phase import simulator
    from knob_skin import pad_points
    def grade(y,metrics,i):
        gg=fk(y,prior['parents'],z['world_transform']);pts,area,slices=pad_points(k,z,gg,mat,24);fn=simulator(geo,area,slices);ang,hits,peak=fn(pts,.65);deg=np.rad2deg(ang-geo[1]);cov=float(hits[abs(np.diff(geo[1]))>np.deg2rad(.12)].mean());pre=abs(deg[:a+1]).max()
        out=dict(angle_error=float(deg[-1]),pre=float(pre),coverage=cov,rmse=float(np.mean(deg**2)**.5))
        failure=int(abs(deg[-1])>=8 or cov<=.9 or pre>=3)
        obsc=0.
        if visible:
            arm=[names.index(s+'_'+nm) for nm in ('Upperarm','Forearm','Hand')];gaps=[]
            for f in sample:
                tips=np.stack([sk.points(gg[f])[pad].mean(0)*.001 for pad in sk.tip[:3]])
                ray=tips-C[f];ll=np.linalg.norm(ray,axis=1);ray/=ll[:,None];margins=[]
                for u,w,r in ((arm[0],arm[1],.068),(arm[1],arm[2],.047)):
                    ps=gg[f,u,:3,3]+(gg[f,w,:3,3]-gg[f,u,:3,3])*np.linspace(0,.95,15)[:,None];vec=ps[:,None]-C[f];d=(vec*ray[None]).sum(2);side=np.linalg.norm(vec-d[:,:,None]*ray[None],axis=2)-r;margins.append(np.maximum(side,np.maximum(-d,d-ll+.015)).min(0))
                gaps.append(np.min(margins,axis=0))
            obsc=float((np.asarray(gaps)<0).mean());out['occluded']=obsc
        return (int(metrics[0]>0)+int(metrics[1]>1.7)+failure+int(obsc>.15),int(metrics[0]),float(metrics[1])+obsc*5,float(abs(deg[-1])+pre+35*(1-cov)+.008*metrics[3])),out
    vcols=(p-center)@long;nc=(p-center)@normal;bound=np.quantile(abs(vcols[h>hi-(hi-lo)*.5]),.80)
    for sign in [1,-1]:
        target=[];norms=[]
        for offset,part in [(0.,sign),(-.48,-sign),(.48,-sign)]:
            hh=hi-.42*(hi-lo);valid=(h>hi-.69*(hi-lo))&(h<hi-.15*(hi-lo))&(abs(n@normal)>.55)&(nc*part>.001)
            if valid.sum()<5:valid=(h>hi-.7*(hi-lo))&(nc*part>0)
            fac=(vcols-offset*bound)**2+(h-hh)**2+.55*(nc-np.median(nc[valid]))**2;ids=np.flatnonzero(valid);v=ids[np.argmin(fac[ids])];target.append(p[v]);q=n[v];norms.append(q if q@normal*part>0 else -q)
        patch=dict(kind='opposed raised knob faces',intent='knob',digits=[0,1,2],points=np.asarray(target),normals=np.asarray(norms),up=up)
        y=x.copy();rec=handle_ik.fit_grip(k,0,e,y,z,g,solid=True,transport=True,pad_preload=False,patch_override=patch,candidate_grade=grade,view_direction=eye_vec if visible else None)
        opts.append((tuple(rec['selection']),y,rec));print(k,sign,rec['selection'],flush=True)
    _,y,rec=min(opts,key=lambda u:u[0]);dst=folder/variant/k;dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**dict(z,local=y));(dst/'config.json').write_text(json.dumps(dict(scene_override=info,root_offset_m=read(src.with_name('config.json')).get('root_offset_m',[0.,0.,0.]),source=pa,parent_sha=sha(src),worker_sha256=sha(dst/'worker.npz'),solver_sha=sha(__file__),recipe=rec)))
    evaluate(k,variant);assess((variant,k));q=summarize(k,variant);physical=measure(k,variant,geo);print(k,q['geometry_reasons'],physical['trials']['1000-0.65-hand1'],flush=True)
    render(k,V)
if __name__=='__main__':
    key=__import__('os').environ['A1_STOVE'];run_task(key)
