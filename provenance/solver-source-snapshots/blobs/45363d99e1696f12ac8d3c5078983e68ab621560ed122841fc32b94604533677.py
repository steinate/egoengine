from solve import *
def paired(g):
    fun=ct.CDLL(str(dest/'digits.so')).between;P=ct.c_void_p;fun.argtypes=[P,ct.c_int,ct.c_int,P,P,P];fun.restype=None
    L,R=skins['L'],skins['R'];indices=[*L.faces,*[v+len(L.coef) for v in R.faces]]
    F=np.ascontiguousarray(np.concatenate(indices),np.int32);off=np.array([0,*np.cumsum([len(v) for v in indices])],np.int32)
    out=[]
    for start in range(0,len(g),60):
        G=g[start:start+60];points=np.ascontiguousarray(np.concatenate([whole_skin(G,L),whole_skin(G,R)],1)*1000,dtype=np.float64)
        mask=np.zeros(len(G),np.int32);fun(points.ctypes.data,len(G),points.shape[1],F.ctypes.data,off.ctypes.data,mask.ctypes.data);out.extend(mask.tolist())
    return np.array(out)
def one(r):
    p=dest/r['key'];z=np.load(p/'worker.npz');g=fk(z['local'],parents,z['world_transform']);mask=paired(g);res=dict(worker_sha256=hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest(),frames=np.flatnonzero(mask).tolist());(p/'bilateral.json').write_text(json.dumps(res));return r['key'],len(res['frames'])
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        for k,n in pool.map(one,read(dest/'index.json')):
            if n:print(k,n,flush=True)
