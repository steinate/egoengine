from solve import *
def measure(r):
    p=dest/r['key'];z=np.load(p/'worker.npz');x=z['local'];out={}
    for s in 'LR':
        for j in jids(s)+list(finger_bones(s).ravel()):
            ang=deg(np.linalg.norm(matrot(tr(x[1:,j,:3,:3])@x[:-1,j,:3,:3]),axis=-1));out[names[j]]=dict(max=round(float(ang.max()),2),p99=round(float(np.percentile(ang,99)),2),worst=int(1+ang.argmax()))
    return r['key'],out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:out=dict(pool.map(measure,read(dest/'index.json')))
    (dest/'velocity.json').write_text(json.dumps(out))
