"""Identify the real cup-handle faces using CAD connected components in welded material coordinates."""
from cup_table_fit import *
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def data():
    tri,T=extract(K,0);v,idx=np.unique(tri.reshape(-1,3).round(6),axis=0,return_inverse=True);fac=idx.reshape(-1,3)
    ed=np.concatenate((fac[:,[0,1]],fac[:,[1,2]],fac[:,[2,0]]))
    graph=coo_matrix((np.ones(len(ed)),(ed[:,0],ed[:,1])),shape=(len(v),len(v)))
    n,labels=connected_components(graph,directed=False);tags=labels[fac[:,0]]
    print('cad components',[(i,int((tags==i).sum()),v[labels==i].min(0).round(4),v[labels==i].max(0).round(4)) for i in range(n) if (tags==i).sum()>50],flush=True)
    return tri,tags
if __name__=='__main__':data()

def measure(v):
    src,z,g,_,_=setup(v=v);results=[]
    for j,e in enumerate(specs[K]['windows']):
        tri,T=extract(K,j);points=np.unique(tri.reshape(-1,3),axis=0);sk=skins[e['side']]
        cz=(points[:,2].max()+points[:,2].min())/2
        cx=points[:,0].min()+np.ptp(points[:,2])/2
        ygrid=np.linspace(points[:,1].min(),points[:,1].max(),140)
        back=points[points[:,0]<cx];r=np.linalg.norm(back[:,[0,2]]-[cx,cz],axis=1)
        rad=np.array([np.max(r[abs(back[:,1]-yy)<.00055]) if (abs(back[:,1]-yy)<.00055).any() else np.nan for yy in ygrid]);ok=np.isfinite(rad);rad=np.interp(ygrid,ygrid[ok],rad[ok])
        tree=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));witness=[]
        for f in range(e['begin'],e['end']):
            ids=np.concatenate(sk.tip);P=(sk.points(g[f])[ids]*.001-T[f,:3,3])@T[f,:3,:3];ref=tree.compute_closest_points(tensor(P),nthreads=1)['points'].numpy()
            outside=np.linalg.norm(ref[:,[0,2]]-[cx,cz],axis=1)-np.interp(ref[:,1],ygrid,rad)
            near=(np.linalg.norm(P-ref,axis=1)<.0035)&(ref[:,0]>cx)&(outside>.0018)
            by=[int(m.sum()) for m in np.split(near,np.cumsum([len(e) for e in sk.tip])[:-1])];witness.append(by)
        q=np.asarray(witness);hit=(q[:,0]>=3)&(q[:,1:].max(1)>=3);results.append(dict(side=e['side'],start=e['begin'],end=e['end'],confirmed=int(hit.sum()),frames=len(hit),witness=witness))
    out=HERE/'cup_handle_faces'/v;out.mkdir(parents=True,exist_ok=True);(out/(K+'.json')).write_text(json.dumps(dict(worker=sha(src),geometry='nearest CAD face beyond cylindrical body by 1.8 mm',events=results)));print(v,[(r['confirmed'],r['frames']) for r in results],flush=True)
