"""Use the stationary fixture as an independent tabletop-height witness in an ablation run."""
from qualification import *
from mesh_parts import extract
def sample(k):
    row=specs[k];e=row['windows'][0];name=e['object'];fs=run/'a1-hoi-quality'/k/'objects'
    objects={};scene=Usd.Stage.Open(row['input']['stage'])
    for d in fs.iterdir():
        if not (d/'field.npz').exists():continue
        tri=np.load(d/'tri.npz')['tri'];T=np.load(d/'field.npz')['T'];p=tri.reshape(-1,3)@T[0,:3,:3].T+T[0,:3,3];v=np.unique(p.round(8),axis=0);low=v[v[:,2]<=v[:,2].min()+.001]
        objects[d.name]=dict(z_min=float(v[:,2].min()),points_near_plane=len(low),support_footprint_m=np.ptp(low[:,:2],axis=0).tolist(),moving=float(np.max(np.abs(T-T[0]))))
    candidates=[(n,x) for n,x in objects.items() if n!=name and x['moving']<.005 and min(x['support_footprint_m'])>.015]
    if len(candidates)!=1:return
    fi,wit=candidates[0];corners=np.asarray(tables[k]['corners']);out=HERE/'table_witness';out.mkdir(exist_ok=True);(out/(k+'.json')).write_text(json.dumps(dict(fixture=fi,object=name,objects=objects,measured_table=float(np.median(corners[:,2])),witness_height=wit['z_min'],source=row['input']['stage'])))
if __name__=='__main__':
    for k in plan:
        if k.startswith(('insert_the_flower','insert_the_markpen','hang_the_cup')):sample(k)
