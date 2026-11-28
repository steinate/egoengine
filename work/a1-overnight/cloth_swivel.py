"""Rotate the wrist about an actual two-pad cloth pinch, clearing neighboring layers without opening it."""
from qualification import *
from lock import realize,ease,R
from patchaudit import patches
from cloth_material import verify_full
from cloth_relative import audit as relative
from scipy.ndimage import gaussian_filter1d,median_filter
from scipy.spatial import ConvexHull
import os
V='overnight_cloth_swivel'
def solve(k):
    row=specs[k];v='overnight_cloth_digits';src=worker_path(k,v);z=dict(np.load(src));x=z['local'].copy();geo=Geometry(run,dict(row['input'],key=k));stage=Usd.Stage.Open(read(Path(row['input']['layout'])/'fit.json')['source']);me=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'));attr=me.GetPointsAttr();faces=np.asarray(me.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);corn=np.array(tables[k]['corners']);eq=ConvexHull(corn[:,:2]).equations;top=np.median(corn[:,2]);n=len(x);fr=np.arange(n);config=[]
    for j,e in enumerate(row['windows']):
        G=fk(x,prior['parents'],z['world_transform']);s=e['side'][0].upper();sk=skins[s];w=names.index(s+'_Hand');W=G[:,w];a,b=e['begin'],e['end'];fs=np.unique(np.r_[np.arange(a,b,5),b-1]);tar=target_for(geo,e,z);tri=np.concatenate(sk.faces);ed=np.unique(np.sort(np.r_[tri[:,[0,1]],tri[:,[1,2]],tri[:,[0,2]]],axis=1),axis=0);angles=np.deg2rad(np.arange(-96,97,8));axis0=None;centers=[];axes=[];costs=[]
        for f in fs:
            P=sk.points(G[f])*.001;obj,M=tar(f);vtx=np.asarray(attr.Get(int(z['source_frame'][f])+1));layer=objtree(vtx,faces)
            depth=[];samples=[];normals=[]
            for pad in sk.tip:
                p=P[pad]@M[:3,:3].T+M[:3,3];q=obj.compute_closest_points(tensor(p),nthreads=1);p0=q['points'].numpy();d=np.linalg.norm(p-p0,axis=1);ix=np.argsort(d)[:8];depth.append(d[ix].mean());samples.append(P[pad[ix]].mean(0));nr=q['primitive_normals'].numpy()[ix]@M[:3,:3];nr*=np.where(np.einsum('ij,ij->i',P[pad[ix]]-(p0[ix]-M[:3,3])@M[:3,:3],nr)<0,-1,1)[:,None];normals.append(unit(nr.mean(0)))
            other=min(range(1,5),key=lambda d:depth[d]+.004*max(0,np.dot(normals[d],normals[0])+.35))
            hinge=(samples[other]+samples[0])*.5;axis=unit(samples[0]-samples[other])
            if np.linalg.norm(samples[0]-samples[other])<.004:axis=normals[0]
            if axis0 is not None and np.dot(axis,axis0)<0:axis*=-1
            axis0=axis.copy();centers.append(hinge);axes.append(axis);pen=[]
            for theta in angles:
                rot=R.from_rotvec(theta*axis).as_matrix();pts=(P-hinge)@rot.T+hinge
                d=layer.compute_distance(tensor(pts),nthreads=1).numpy();near=ed[d[ed].min(1)<.012];cross=raycross(layer,pts,near) if len(near) else 0;ok=patches(pts*1000,sk,obj,M,True)
                table=np.minimum(-(pts[:,:2]@eq[:,:2].T+eq[:,2]).max(1),top-pts[:,2]).max()*1000
                arr=G[f,names.index(s+'_Upperarm'),:3,3];el=G[f,names.index(s+'_Forearm'),:3,3];wrist=rot@(W[f,:3,3]-hinge)+hinge;length=np.linalg.norm(arr-el)+np.linalg.norm(el-W[f,:3,3]);reach=max(0,1000*(np.linalg.norm(wrist-arr)-length))
                pen.append(70*min(10,cross)+7*max(0,cross-10)+130*int(not ok)+32*max(0,table-.8)**2+13*reach**2+1.5*theta**2)
            costs.append(pen)
        C=np.array(costs);prev=C[0];links=[];diff=(angles[:,None]-angles[None,:])**2
        for cs in C[1:]:
            vprev=prev[:,None]+120*diff;ix=vprev.argmin(0);prev=vprev[ix,np.arange(len(ix))]+cs;links.append(ix)
        idx=[int(prev.argmin())]
        for q in links[::-1]:idx.append(int(q[idx[-1]]))
        raw=angles[idx[::-1]];ang=gaussian_filter1d(np.interp(fr,fs,raw),2)
        ctr=np.column_stack([np.interp(fr,fs,np.array(centers)[:,j]) for j in range(3)]);ax=unit(np.column_stack([np.interp(fr,fs,np.array(axes)[:,j]) for j in range(3)]));weight=ease((fr-a+16)/16)*ease((b+15-fr)/16)
        for other in row['windows']:
            if other is e or other['side']!=e['side']:continue
            weight[other['begin']:other['end']]=0
        rr=R.from_rotvec(ax*(ang*weight)[:,None]).as_matrix();ww=W.copy();ww[:,:3,:3]=rr@W[:,:3,:3];ww[:,:3,3]=(rr@(W[:,:3,3]-ctr)[...,None])[...,0]+ctr;old=x.copy();realize(x,G,s,ww);unaffected=abs(ang*weight)<1e-8;x[unaffected]=old[unaffected]
        config.append(dict(event=j,frames=fs.tolist(),pivot_m=np.array(centers).tolist(),axes=np.array(axes).tolist(),angle_rad=raw.tolist(),sample_cost_before=float(C[:,len(angles)//2].sum()),sample_cost_after=float(C[np.arange(len(fs)),idx[::-1]].sum())))
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=v,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),events=config)))
    os.environ['A1_CLOTH_VARIANT']=V;verify_full(k,row['windows']);evaluate(k,V);assess((V,k));qr=summarize(k,V);relative(k);print(k,qr['geometry_reasons'],qr['miss'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.cloth-pivot-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,['fold_towels','fold_short_shirts','fold_short_pants']))
