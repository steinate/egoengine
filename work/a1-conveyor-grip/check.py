"""Compare original and fitted native skin on every recorded hold frame."""
from geometry import *
from audit import hits
import json
R=Path.home()/'Documents/Codex/artifacts'
C=R/'a1-conveyor-grip'
def measure(g,sk,row,objects,palm,pads,area,table):
    target=objects/row['object'];T,sd=field_data(target/'field.npz')
    support=field_data(objects/row['support']/'field.npz') if row.get('support') else None
    axis=np.array(row['thumb_face_normal']);v3=np.unique(np.load(target/'tri.npz')['tri'].reshape(-1,3),axis=0)*1000
    axes=np.linalg.svd(np.cov(v3.T))[0][:,:2];eq=ConvexHull(v3@axes).equations
    edge_axes=table[[1,2]]-table[0];length=np.linalg.norm(edge_axes,axis=1);edge_axes=edge_axes/length[:,None]
    rows=[];motion=[];approach=[];skin_pads=np.unique(np.concatenate([palm,*pads]))
    probes=np.eye(3)*.8;op=row['kind']=='edge';near_limit=2.
    support_approach=[];table_approach=[]
    for f in range(row['end_exclusive']):
        world=sk.points(g[f]);v=(world-T[f,:3,3]*1000)@T[f,:3,:3];d=sd(v)
        if f<row['start']:
            approach.append(max(0,-d.min()))
            coord=(world-table[0])@edge_axes.T
            floor=np.maximum(np.maximum(-coord,coord-length).max(-1),world[:,2]-table[0,2]).min()
            table_approach.append(max(0,-floor))
            if support:
                st,ss=support;support_approach.append(max(0,-ss((world-st[f,:3,3]*1000)@st[f,:3,:3]).min()))
            continue
        def patch(ids,sign):
            cand=ids[abs(d[ids])<=near_limit]
            if not len(cand):return np.empty((0,3)),np.empty((0,3))
            q=v[cand];norm=unit(np.column_stack([sd(q+p)-sd(q-p) for p in probes]))
            band=-(q@axes@eq[:,:2].T+eq[:,2]).max(1)
            keep=(norm@axis*sign>.35)&(band<23)
            return q[keep],norm[keep]
        good=False
        if op:
            a,na=patch(pads[0],1);c,nc=patch(np.concatenate(pads[1:3]),-1)
            if len(a) and len(c):
                span=c[None]-a[:,None];width=np.linalg.norm(span,axis=2);line=span/width[:,:,None].clip(.001)
                good=np.any((na@nc.T<-.35)&((na[:,None]*line).sum(2)<-.15)&((nc[None]*line).sum(2)>.15)&(width<35)&(width>2))
        xy=(world-table[0])@edge_axes.T
        table_gap=np.maximum(np.maximum(-xy,xy-length).max(-1),world[:,2]-table[0,2]).min()
        support_gap=0
        if support:
            st,ss=support;support_gap=ss((world-st[f,:3,3]*1000)@st[f,:3,:3]).min()
        close=abs(d)<=near_limit
        rows.append([max(0,-d.min()),area[palm][close[palm]].sum(),area[skin_pads][close[skin_pads]].sum(),good,hits(world[sk.faces[1]],world[sk.faces[2]])>0,max(0,-table_gap),max(0,-support_gap)])
        motion.append(np.concatenate([v[ids].mean(0)[None] for ids in [palm,*pads[:3]]]))
    a=np.array(rows);m=np.array(motion);rnd=lambda x:round(float(x),3)
    return dict(frames=len(rows),max_depth_mm=rnd(a[:,0].max()),p95_depth_mm=rnd(np.percentile(a[:,0],95)),palm_near_mm2=rnd(np.median(a[:,1])),pads_and_palm_near_mm2=rnd(np.median(a[:,2])),edge_opposed_pct=rnd(100*a[:,3].mean()) if op else None,index_middle_crossing_frames=int(a[:,4].sum()),p95_relative_motion_10frames_mm=rnd(np.percentile(np.linalg.norm(m[10:]-m[:-10],axis=2),95)),approach_max_depth_mm=rnd(max(approach)),prehold_frames=len(approach),prehold_table_pen_mm=rnd(max(table_approach)),prehold_support_pen_mm=rnd(max(support_approach)) if support else None,table_max_pen_mm=rnd(a[:,5].max()),support_max_pen_mm=rnd(a[:,6].max()) if support else None)
def main(k):
    root=C/__import__('os').environ.get('CONVEYOR_VERSION','fitted')/k;report=json.loads((root/'config.json').read_text());h=np.load(R/'a1-renderpeople-sample/prior.npz');base=np.load(R/'a1-camera-release/release/final'/k/'worker.npz');cand=np.load(root/'worker.npz')
    for j in base.files:
        if j=='local':continue
        if j=='world_transform' and 'translation_m' in report.get('stance_adjustment',{}):
            expected=base[j].copy();expected[:3,3]+=report['stance_adjustment']['translation_m']
            assert np.allclose(cand[j],expected,atol=1e-8)
        else:assert np.array_equal(base[j],cand[j]),j
    expected=base['local'][...,:3,3].copy()
    stance=report.get('stance_adjustment',{})
    if 'pelvis_translation_m' in stance:
        b,e=stance['transition_frames'];t=np.clip((np.arange(len(expected))-b)/(e-b),0,1);dp=(t*t*(3-2*t))[:,None]*stance['pelvis_translation_m']
        expected[:,stance['root_indices']]+=(dp@np.linalg.inv(base['world_transform'][:3,:3]).T)[:,None,:]
    assert np.array_equal(expected,cand['local'][...,:3,3])
    table=np.array(json.loads((C/'a1-layout'/k/'fit.json').read_text())['table_corners'])*1000
    metrics={}
    for ev in report['events']:
        skpath=R/'a1-slender-grip/a1-slender-grip'/('skin-'+ev['side']+'.npz')
        sk=Skin(skpath,h,ev['side']);pg=pad_geometry(h,sk,skpath,ev['side']);compar={}
        for label,z in [('before',base),('after',cand)]:
            g=fk(z['local'],h['parents'],z['world_transform']);compar[label]=measure(g,sk,ev,C/'a1-hoi-quality'/k/'objects',*pg,table)
        metrics[ev['object']]=compar;print(ev['object'],compar,flush=True)
    (root/'metrics.json').write_text(json.dumps(metrics,indent=2))
if __name__=='__main__':
    for k in sys.argv[1:]:main(k)
