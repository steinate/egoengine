from targets import *
sys.path.insert(0,str(run/'a1-hoi-quality'))
from quality import ArmSkin,Human,table_distance
def table(k,n,s,ver):
 m,d,h,g,e,b,end,tri,T,c,u=frames(k,n,s);dr=out/ver/'final'/k
 if m.get('layout'):fit=read(Path(m['layout'])/'fit.json')
 else:
    stage=Usd.Stage.Open(m['stage']);cache=UsdGeom.BBoxCache(Usd.TimeCode(0),['default','render']);opts=[]
    for prim in stage.Traverse():
       if 'table' not in prim.GetName().lower():continue
       bounds=cache.ComputeWorldBound(prim).ComputeAlignedRange();lo=np.array(bounds.GetMin());hi=np.array(bounds.GetMax())
       if abs(hi[2]-c[2])<.12 and min((hi-lo)[:2])>.38:opts.append((abs(hi[2]-c[2]),lo,hi,str(prim.GetPath())))
    if not opts:print('NO TABLE REGISTERED',flush=True);return
    _,lo,hi,path=sorted(opts,key=lambda x:x[0])[0];print('table',path,lo,hi,flush=True);fit={'table_corners':[[lo[0],lo[1],hi[2]],[hi[0],lo[1],hi[2]],[lo[0],hi[1],hi[2]]]}
 reports={}
 for label,f in [('old',src/'final'/k/'worker.npz'),('new',dr/'worker.npz')]:
    d=np.load(f);A=ArmSkin(Human(),s,d['local'],d['world_transform']);p,_=A.vertices();v=table_distance(p,fit).amin(1).cpu().numpy()*1000;reports[label]=dict(min_mm=float(v[b:end].min()),penetration_over_3mm_frames=int(sum(v[b:end]<-3)),pregrasp_mm=float(v[max(b-25,0):b].min()))
 write(dr/'table-validation.json',reports);print(reports)
if __name__=='__main__':table(*sys.argv[2:6])
