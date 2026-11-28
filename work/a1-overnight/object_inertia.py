"""Read mass only when an activated event can be associated to an authored, unambiguous rigid body."""
from qualification import *
from mesh_parts import target_id
def inspect(k):
    m=specs[k]['input'];stage=Usd.Stage.Open(m['stage']);layout=m.get('layout');fit=read(Path(layout)/'fit.json') if layout and (Path(layout)/'fit.json').exists() else {};rows={}
    for e in specs[k]['windows']:
        obj=target_id(e)
        if not obj or obj in rows:continue
        names0=[fit.get('paths',{}).get(obj,''),'/World/'+obj,'/World/Food' if e.get('mode')=='food' else ''];result=None
        for name in names0:
            if not name:continue
            prim=stage.GetPrimAtPath(name.split('.')[0])
            if not prim.IsValid():continue
            while str(prim.GetPath()).count('/')>2:prim=prim.GetParent()
            props=[]
            for child in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
                f=child.GetAttribute('physics:mass')
                if f and f.HasAuthoredValueOpinion() and f.Get() is not None and f.Get()>0:
                    mat=[]
                    for typ in ['physics:centerOfMass','physics:diagonalInertia','physics:principalAxes']:
                        attr=child.GetAttribute(typ)
                        if attr and attr.HasAuthoredValueOpinion():mat.append([typ,str(attr.Get())])
                    props.append(dict(mass_kg=float(f.Get()),prim=str(child.GetPath()),inertia=mat))
            if props:
                result=dict(root=str(prim.GetPath()),bodies=props);break
        rows[obj]=result
    out=HERE/'asset_mass';out.mkdir(exist_ok=True);(out/(k+'.json')).write_text(json.dumps(dict(stage=m['stage'],values=rows)));print(k,{p:None if not v else [p['mass_kg'] for p in v['bodies']] for p,v in rows.items()},flush=True)
def safe(k):
    try:inspect(k)
    except Exception:(HERE/(k+'.mass-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,[k for k in plan if not plan[k]['freeze']]))
