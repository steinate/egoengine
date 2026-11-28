"""Choose a reachable pair of handle faces using actual torso/table clearance and finger support."""
from handle_ik import *
from hook_handle import upper_bridge
from body_path import mesh_model,clearance
from support_test import run_one
from grade import limits
from scipy.spatial import ConvexHull
from render_queue import render

def solve(k='organize_the_colorful_cups'):
    parent='overnight_compliant_carry';v='overnight_secured_handle';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();table=np.asarray(tables[k]['corners']);floor=np.median(table[:,2]);eq=ConvexHull(table[:,:2]).equations;recipes=[]
    for j,e in enumerate(specs[k]['windows']):
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));s=e['side'][0].upper();tri,T=extract(k,j);G=fk(x,prior['parents'],z['world_transform']);sk=skins[s];m=patch(k,j);pts=np.unique(np.r_[np.linspace(a,b-1,40,dtype=int),a,b-1]);models=[mesh_model(s,'forearm'),mesh_model(s,'hand')];joints=[names.index(s+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')];candidate=[]
        def rank(Y,metrics,i):
            geom=fk(Y[pts],prior['parents'],z['world_transform']);inside=clearance(models,geom,s,8).min();P=np.stack([sk.points(gg)[::3] for gg in geom])*.001;dx=np.minimum(-(P[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),floor-P[:,:,2]).max()*1000
            excess=np.maximum(0,np.rad2deg(R.from_matrix((prior['rest'][joints,:3,:3].transpose(0,2,1)@Y[pts][:,joints,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(len(pts),4)-[limits(names[h])[0] for h in joints]).max()
            return (int(metrics[0]>0)+int(metrics[1]>3.4)+int(inside<-15)+int(dx>2)+int(excess>1.2),metrics[0]*8+metrics[1]+max(0,-8-inside)*3+max(0,dx-.6)*4+excess*2+.0001*metrics[3]),dict(torso_mm=float(inside),table_mm=float(dx),limit_excess_deg=float(excess))
        variants=[m]
        try:variants.append(upper_bridge(tri,m))
        except ValueError:pass
        for patch0 in variants:
            y=x.copy();rec=fit_grip(k,j,e,y,z,G,transport=True,pad_preload=True,force_balance=True,body_envelope=True,table_floor=floor,patch_override=patch0,candidate_grade=rank)
            candidate.append((tuple(rec['selection']),y,rec))
        _,x,rec=min(candidate,key=lambda c:c[0]);recipes.append(rec);print(k,j,rec['selection'],flush=True)
    d=folder/v/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha256=sha(src),solver_sha256=sha(__file__),ik_sha256=sha(HERE/'handle_ik.py'),worker_sha256=sha(d/'worker.npz'),events=recipes)))
    evaluate(k,v);assess((v,k));audit_part((k,v));run_one((k,v));q=summarize(k,v);print(k,q['geometry_reasons'],flush=True)
    if not q['geometry_reasons']:render(k,v)
