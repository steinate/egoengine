from tactile_grip import *
def work(f):
    q=json.loads(f.read_text());p=ART/'airborne'/q['variant']/q['key']/str(q['event'])/'probe.npz'
    try:
        r=LinkedRig(p);dest=ART/'wrench_servo'/q['variant']/q['key']/str(q['event']);dest.mkdir(exist_ok=True,parents=True);eng={m:DistalPads(r,m) for m in ['balanced','opposed']};short=[]
        for mode,kp,force in product(eng,[430,1300],[1.5,3.8,7.5]):
            s,_=eng[mode].run(80,kp,force,.65,window=20,wrench=True);score=s['max_error_mm']+.8*s['max_angle_deg']-s['frames_simulated']*3
            short.append((score,[mode,kp,force],s))
        opts=[]
        for _,par,_ in sorted(short,key=lambda x:x[0])[:3]:
            mode,kp,force=par;s,rr=eng[mode].run(80,kp,force,.65,record=True,wrench=True);opts.append((s['max_error_mm']+.8*s['max_angle_deg'],par,s,rr))
        _,par,s,rr=min(opts,key=lambda t:t[0]);mode,kp,force=par;weak,_=eng[mode].run(80,kp,force,.45,record=True,wrench=True);np.savez_compressed(dest/'executed.npz',local_R=rr,bone_ids=r.bones,frame=np.arange(r.a,r.b))
        meta=dict(**r.meta,solver=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('tactile_grip.py').read_bytes()).hexdigest(),method='material fingertip surface force distribution, bounded joint torques, transverse impedance and gravity on free object',preload_steps=80,mu=[.65,.45],mass_kg=r.mass,authored_mass=r.source_mass,params=par,nominal=s,sensitivity=weak,seeds=short)
        (dest/'trial.json').write_text(json.dumps(meta));print(q['key'],q['event'],s['passed'],round(s['max_error_mm'],2),round(s['max_angle_deg'],1),weak['passed'],flush=True)
    except Exception:print(q['key'],traceback.format_exc(),flush=True)
if __name__=='__main__':
    files=list(ART.glob('linked_sampling/*/*/*/trial.json'));files.sort(key=lambda f:f.parent.name!='0'); 
    with ProcessPoolExecutor(4) as ex:list(ex.map(work,files))
