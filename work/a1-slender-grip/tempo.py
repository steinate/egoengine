from contact_gaps import *
from release_motion import ease
def compute(root,key):
 cache=root/'a1-slender-grip';h=np.load(root/'a1-renderpeople-sample/prior.npz')
 cfg=json.loads((cache/'stable'/key/'config.json').read_text())
 src=np.load(cache/'opposed'/key/'worker.npz')
 z=dict(src);lt=z['local'];g=fk(lt,h['parents'],z['world_transform'])
 for ev in cfg['events']:
    row=ev['source'];s=row['side'];sk=Skin(cache/f'a1-slender-grip/skin-{s}.npz',h,s);field=cache/'a1-hoi-quality'/key/'objects'/row['object']/'field.npz';T,sd=field_data(field)
    b,e=row['start'],row['stop'];donor=ev['transport']['anchor_frame_sequence'][0]
    arm=[sk.names.index(s+'_'+n) for n in ('Clavicle','Upperarm','Forearm','Hand')]
    fingers=[sk.names.index(s+'_'+n+str(i)) for n in DIGITS0 for i in (1,2,3)]
    rest=h['rest'][arm,:3,:3];torso=h['parents'][arm[0]];rel=np.linalg.inv(T[donor])@g[donor,arm[-1]]
    lo=np.array([-.15,-.4,-2.7,-2.7,-2.7,.1,-1.65,-.4,-.85]);hi=np.array([.65,.4,2.7,2.7,2.7,2.45,1.65,.4,.85])
    boundary=np.load(cache/'bounded'/key/'worker.npz')['local']
    guide=np.stack([native_params(m,rest) for m in boundary[:,arm,:3,:3]])
    from scipy.ndimage import gaussian_filter1d
    guide=gaussian_filter1d(guide,2,axis=0)
    for order in (range(1,len(guide)),range(len(guide)-2,-1,-1),range(1,len(guide))):
        earlier=1 if order.step>0 else -1
        for i in order:
            dq=guide[i,6:]-guide[i-earlier,6:]
            guide[i,6:]=guide[i-earlier,6:]+dq*min(1,.075/max(1e-7,np.linalg.norm(dq)))
    qs=None
    for f in range(b,e):
        target=np.linalg.inv(g[f,torso])@T[f]@rel;m=src['local'][f,arm].astype(float)
        q0=native_params(m[:,:3,:3],rest).clip(lo+1e-7,hi-1e-7)
        offset=m[:,:3,:3]@native_mats(q0,rest).transpose(0,2,1)
        if qs is None:qs=guide[f].clip(lo+.000001,hi-.000001)
        def residual(q):
            mats=offset@native_mats(q,rest);P=m[0,:3,3].copy();R=mats[0]
            for i in (1,2,3):P+=R@m[i,:3,3];R=R@mats[i]
            return np.r_[1800*(P-target[:3,3]),150*Rot.from_matrix(R.T@target[:3,:3]).as_rotvec(),(q-q0)*2,(q-qs)*12, (q[6:]-guide[f,6:])*140]
        q=least_squares(residual,qs,bounds=(lo,hi),max_nfev=32,ftol=1e-5).x
        qs=q
        lt[f,arm,:3,:3]=offset@native_mats(q,rest)
    lt[b:e,fingers,:3,:3]=src['local'][donor,fingers,:3,:3]
    # Blend the arm offsets onto the source approach and release to avoid a boundary jump.
    for f,idx in ((b,np.arange(max(0,b-22),b)),(e-1,np.arange(e,min(len(lt),e+22)))):
        gain=ease(1-abs(idx-f)/23)
        old=src['local'][idx[:,None],arm,:3,:3];corr=src['local'][f,arm,:3,:3].transpose(0,2,1)@lt[f,arm,:3,:3]
        lt[idx[:,None],arm,:3,:3]=mix(old,old@corr,gain[:,None,None])
    ev['after']=audit(fk(lt,h['parents'],z['world_transform']),sk,field,b,e,1)
    print(key,s,ev['after'],flush=True)
 out=cache/'tempo'/key;out.mkdir(exist_ok=True,parents=True);np.savez_compressed(out/'worker.npz',**z)
 cfg.update(worker=sha(out/'worker.npz'),bounded_solver=sha(Path(__file__)));(out/'config.json').write_text(json.dumps(cfg))
DIGITS0=('Thumb','Index','Mid','Ring','Pinky')
if __name__=='__main__':
 for k in sys.argv[1:]:compute(Path.home()/'Documents/Codex/artifacts',k)
