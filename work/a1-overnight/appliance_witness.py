"""Attribute local intersections to individual visual shell meshes and test the food trajectory independently of the Worker."""
from appliance import *
from mesh_parts import extract
from scipy.spatial import cKDTree
def prepare(k):
    st=Usd.Stage.Open(specs[k]['input']['stage']);root=st.GetPrimAtPath('/World/Mechanism');parts=[];P=[];ti=[];ids=[]
    for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        mesh=UsdGeom.Mesh(p);name=str(p.GetPath()).lower()
        if not p.IsA(UsdGeom.Mesh) or any(tag in name for tag in ('contact_link','collis','/food')) or mesh.ComputeVisibility(0)=='invisible' or mesh.ComputePurpose() in ('guide','proxy'):continue
        x=triangles(p).reshape(-1,3);m=np.asarray(mesh.ComputeLocalToWorldTransform(0)).T;x=x@m[:3,:3].T+m[:3,3];i=len(parts);parts.append(str(p.GetPath()));P.append(x);ids.extend([i]*(len(x)//3))
    cloud=np.concatenate(P);scene=objtree(cloud,np.arange(len(cloud)).reshape(-1,3));return scene,parts,np.array(ids)
def cross(sc,P,ed,lim):
    A=P[ed[:,0]];step=P[ed[:,1]]-A;r=sc.cast_rays(tensor(np.c_[A,step]),nthreads=1);t=r['t_hit'].numpy();ids=r['primitive_ids'].numpy()
    ok=(t>0)&(t<1);d=np.where(ok,np.minimum(t,1-t),0)*np.linalg.norm(step,axis=1)*1000
    return [(int(ids[i]),round(float(d[i]),2),ed[i].tolist()) for i in np.flatnonzero(d>lim)]
def check(k,v):
    z=np.load(worker_path(k,v));gs=fk(z['local'],prior['parents'],z['world_transform']);scene,parts,ids=prepare(k);_,M=shell(k);out=HERE/'appliance_witness'/v;out.mkdir(exist_ok=True,parents=True);res={}
    case=next((j for j,e in enumerate(specs[k]['windows']) if e.get('mode')=='food'),None)
    for s in ['L','R']+(['food'] if case is not None else []):
        if s=='food':
            tri,T=extract(k,case);verts,ind=np.unique(tri.reshape(-1,3).round(8),return_inverse=True,axis=0);tris=ind.reshape(-1,3)
        else:tris=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri']
        ed=np.unique(np.sort(tris[:,[0,1,1,2,2,0]].reshape(-1,2),1),axis=0);frames=[]
        for f,G in enumerate(gs):
            cloud=verts@T[f,:3,:3].T+T[f,:3,3] if s=='food' else skins[s].points(G)*.001
            P=cloud@M[f,:3,:3].T+M[f,:3,3];hits=cross(scene,P,ed,.6)
            if not hits:continue
            choices={};length=[]
            for j,d,edge in hits:
                tag=parts[ids[j]];choices[tag]=choices.get(tag,0)+1;length.append(d)
            sd=scene.compute_signed_distance(tensor(P),nthreads=1,nsamples=3).numpy()
            y=int(sd.argmin());near=scene.compute_closest_points(tensor(P[[y]]));tag=parts[ids[near['primitive_ids'].numpy()[0]]]
            frames.append(dict(frame=f,crossings=choices,peak_local_edge_mm=max(length),all_surface_signed_min_mm=round(1000*float(sd.min()),2),nearest_to_deepest=tag))
        res[s]=frames
    result=dict(key=k,worker=sha(worker_path(k,v)),stage=sha(specs[k]['input']['stage']),variant=v,parts=parts,intersections=res)
    (out/(k+'.json')).write_text(json.dumps(result));print(k,{s:(len(a),max((f['peak_local_edge_mm'] for f in a),default=0),a[len(a)//2] if a else None) for s,a in res.items()},flush=True)
if __name__=='__main__':
    for k,v in [('open_the_microwave_left_arm_part1','overnight_door_escape'),('heat_the_food_in_the_microwave','overnight_food_access'),('open_the_microwave_from_scratch','overnight_shell_route')]:check(k,v)
