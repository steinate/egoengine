"""Audit native skin against the registered torso envelope and project interaction pads into both cameras."""
from refine import *
from scipy.sparse import load_npz
BOD=dest/'a1-body-contact'
shape=dict(np.load(BOD/'shape.npz'));levels=shape['z'];normals=np.stack([np.cos(np.arange(20)*np.pi/10),np.sin(np.arange(20)*np.pi/10)],1)
meshes={s+part:load_npz(BOD/(s+part+'.npz')) for s in 'LR' for part in ('hand','forearm')}
def inspect(k):
    p=dest/k;r=read(p/'task.json');fs=sources(r);z=np.load(p/'worker.npz');G=fk(z['local'],parents,z['world_transform']);sha=hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest();sp=G[:,names.index('Spine02')]
    eyes=G[:,[names.index('L_Eye'),names.index('R_Eye')]][:,:,:3,3].mean(1);inside={}
    for ns,mat in meshes.items():
        dd=[]
        for i,g in enumerate(G):
            pts=mat@g[:,:3,:].transpose(0,2,1).reshape(-1,3);v=(pts-sp[i,:3,3])@sp[i,:3,:3]@shape['chest'].T
            # Fast conservative box rejection, evaluate the whole mesh near the jacket.
            cand=(abs(v[:,0])<.29)&(abs(v[:,1])<.23)&(v[:,2]>=levels[0]-.002)&(v[:,2]<=levels[-1]+.002)
            if not cand.any():dd.append(0.);continue
            y=v[cand];u=np.clip((y[:,2]-levels[0])/(levels[1]-levels[0]),0,len(levels)-1.000001);j=u.astype(int);f=(u-j)[:,None];sup=shape['support'][j]*(1-f)+shape['support'][j+1]*f
            sd=np.maximum.reduce(((y[:,:2]@normals.T-sup).max(1),levels[0]-y[:,2],y[:,2]-levels[-1]));dd.append(max(0.,-sd.min())*1000)
        dd=np.array(dd);inside[ns]=dict(peak=round(float(dd.max()),2),frame=int(dd.argmax()),over22=int((dd>22).sum()))
    views={};contacts=[]
    for v in (r['recorded_view'],'front'):
        cam=np.load(p/v/'extrinsics.npz');T=cam['T_world_from_camera_cv'];K=cam['K_fx_fy_cx_cy'];stats=[]
        for j,e in enumerate(r['events']):
            s=e['side'][0].upper();a,b=e['start'],e['end_exclusive'];ds=e.get('digits') or [0,1,2];p0=pads(G[a:b],s)[:,ds];q=(p0-T[a:b,None,:3,3])@T[a:b,:3,:3];uv=q[:,:,:2]/np.maximum(q[:,:,2:],1e-9)*K[a:b,None,:2]+K[a:b,None,2:]
            seen=(q[:,:,2]>.015)&(uv[:,:,0]>=0)&(uv[:,:,0]<640)&(uv[:,:,1]>=0)&(uv[:,:,1]<360);vframes=seen.any(1);stats.append(dict(event=j,fraction=round(float(vframes.mean()),4),first_outside=int(a+np.argmin(vframes))))
        views[v]=dict(events=stats,eye_offset_m=float(np.median(np.linalg.norm(T[:,:3,3]-eyes,axis=1))))
    for j,e in enumerate(r['events']):
        s=e['side'][0].upper();a,b=e['start'],e['end_exclusive'];fs0=fs[j];digits=e.get('digits') or [0,1,2]
        if not isinstance(fs0,Field) or 0 not in digits or len(digits)<2:continue
        sk=skins[s];scores=[];ii=np.arange(a,b)
        for fr in np.array_split(ii,max(1,len(ii)//30)):
            v=whole_skin(G[fr],sk);t=[]
            for di in digits:
                v0=v[:,sk.tip[di]];sd=fs0.query(v0,fr);idx=abs(sd).argmin(1);points=v0[np.arange(len(fr)),idx][:,None];normal=np.stack([(fs0.query(points+.0008*d,fr)-fs0.query(points-.0008*d,fr))[:,0]/.0016 for d in np.eye(3)],1);t.append((unit(normal),abs(sd[np.arange(len(fr)),idx])))
            n0,d0=t[digits.index(0)];op=np.zeros(len(fr),bool)
            for d0i,(n1,d1) in zip(digits,t):
                if d0i!=0:op|=((n0*n1).sum(1)<-.20)&(d0<.003)&(d1<.003)
            scores.extend(op.tolist())
        contacts.append(dict(event=j,opposed_fraction=round(float(np.mean(scores)),4)))
    (p/'view-audit.json').write_text(json.dumps(dict(worker_sha256=sha,torso=inside,views=views,opposition=contacts)))
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(inspect,[r['key'] for r in read(dest/'index.json')]))
