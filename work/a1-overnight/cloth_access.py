"""Measure when a recorded cloth grasp has clearance for a pad under the actual hem."""
from cloth_follow import *
def audit(k):
    row=specs[k];source=read(Path(row['input']['layout'])/'fit.json')['source'];stage=Usd.Stage.Open(source);me=UsdGeom.Mesh(stage.GetPrimAtPath('/root/model/triangles'))
    z=np.load(worker_path(k,'overnight_cloth_folds'));cfg=read(worker_path(k,'overnight_cloth_folds').with_name('config.json'));pt=me.GetPointsAttr();tri=np.asarray(me.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    tr=np.stack([np.asarray(pt.Get(int(f)+1)) for f in z['source_frame']]);top=np.median(np.asarray(tables[k]['corners'])[:,2]);edge0={e['event']:e['vertices'] for e in cfg['events'] if 'vertices' in e}
    records=[]
    for j,e in enumerate(row['windows']):
        a,b=e['begin'],e['end'];edge=edge0.get(j,[e['vertex']]);adj=tri[np.isin(tri,edge).any(1)];ids=np.unique(adj)
        pos=tr[:,edge].mean(1);z0=(pos[:,2]-top)*1000;local=tr[:,ids,2]*1000;relief=np.ptp(local,axis=1);zclear=z0[a:b];h0=pos[a,2];lift=np.flatnonzero(pos[a:b,2]>h0+.006)
        early=spans(zclear<6.5);rec=dict(event=j,vertices=edge,frames=[a,b],source_vertex=e['vertex'],table_z_m=float(top),height_above_table_mm=[round(float(x),2) for x in np.quantile(zclear,[0,.1,.5,.9,1])],gap_below_pad_frames=int((zclear<6.5).sum()),tight_spans=[[a+i,a+l] for i,l in early],lift_onset=a+int(lift[0]) if len(lift) else None,local_patch_relief_at_onset_mm=float(relief[a]),source_mesh=source)
        records.append(rec)
    out=HERE/'cloth_access';out.mkdir(exist_ok=True);(out/(k+'.json')).write_text(json.dumps(dict(key=k,worker=sha(worker_path(k,'overnight_cloth_folds')),events=records)));print(k,[(e['height_above_table_mm'],e['gap_below_pad_frames'],e['lift_onset'],e['local_patch_relief_at_onset_mm']) for e in records],flush=True)
if __name__=='__main__':
    for k in plan:
        if k.startswith('fold_'):audit(k)
