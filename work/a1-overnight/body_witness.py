"""Report the binding and actual native world position of the most intruding hand or sleeve vertex."""
from anatomic_elbow import *
def inspect(k,v,s='R'):
    src=worker_path(k,v);z=dict(np.load(src));G=fk(z['local'],prior['parents'],z['world_transform']);mat=mesh_model(s,'forearm');ee=names.index(s+'_Forearm');u=names.index(s+'_Upperarm');w=names.index(s+'_Hand');best=(0,None)
    for f,g in enumerate(G):
        p=mat@g[:,:3,:].transpose(0,2,1).reshape(-1,3);ds=distance(p,g[spine]);i=int(np.argmin(ds))
        if ds[i]>=best[0]:continue
        weights=mat[i].toarray().reshape(-1,4)[:,3];ii=np.flatnonzero(weights>.005)
        best=(ds[i],dict(frame=f,vertex=i,weights={names[j]:round(weights[j],3) for j in ii},wrist=g[w,:3,3].tolist(),elbow=g[ee,:3,3].tolist(),shoulder=g[u,:3,3].tolist(),point=p[i].tolist(),chest=g[spine,:3,3].tolist(),elbow_jacket_mm=float(distance(g[ee,:3,3],g[spine])),wrist_jacket_mm=float(distance(g[w,:3,3],g[spine]))))
    print(k,v,best,flush=True)
if __name__=='__main__':
    for k,v in [('open_the_microwave_part2','overnight_anatomic_elbow'),('organize_the_colorful_cups','overnight_material_stance'),('store_the_toothbrushes_part1','overnight_anatomic_elbow')]:inspect(k,v)
    print([(n,names[prior['parents'][j]]) for j,n in enumerate(names) if n.startswith('R_')],flush=True)
