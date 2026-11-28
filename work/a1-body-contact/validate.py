from body import *
from contact import skin_points
sys.path.insert(0,str(run/'a1-idle-review'))
from inspect_pose import table
def check(k,dst,attempt):
    cfg=read(reg/k/'config.json');qa=read(root/'audits'/str(attempt)/(k+'.json'));old=dict(np.load(reg/k/'worker.npz'));new=dict(np.load(dst/'worker.npz'));g,g0=[h.fk(d['local'],d['world_transform']) for d in (new,old)];n=len(g);sc,idx=measure(h,new['local'],np.arange(n)/30)
    axes=evaluate(h,new['local']);ex=float(np.max(sc-h.cap));ax=max(x['max_excess_deg'] for x in axes.values());camset={v:dict(np.load(reg/k/'views'/v/'extrinsics.npz')) for v,x in cfg['views'].items() if v=='eyes' or (v=='tasks' and not x['input'].get('full_body'))}
    surf=table(cfg['views'][cfg['default_view']]['input']);details={}
    for s in 'LR':
        hold=np.zeros(n,bool);park=np.zeros(n,bool)
        a=cfg['idle_arm_solution']['sides'][s]
        for b,z in a['contacts']:hold[b:z]=1
        for b,z in a['parked']:park[b:z]=1
        v=np.linalg.norm(skin_points(run,s,g)-skin_points(run,s,g0),axis=-1)*1000
        wr=g[:,h.idx(s+'_Hand'),:3,:3];rate=geo(wr[1:]@wr[:-1].swapaxes(1,2)).max();half=geo(wr[15:]@wr[:-15].swapaxes(1,2)).max();twist=abs(humeral(h,new['local'],s));visi=0;intrusion=0.
        M=sparse.load_npz(run/'a1-idle-review'/(s+'.npz'))
        for i,G in enumerate(g):
            V=cloud(M,G)
            if surf:
                eq,top=surf;dist=np.maximum((V[:,:2]@eq[:,:2].T+eq[:,2]).max(1),V[:,2]-top).min()
                if dist<-.002:
                    prev=cloud(M,g0[i]);prior=np.maximum((prev[:,:2]@eq[:,:2].T+eq[:,2]).max(1),prev[:,2]-top).min()
                    intrusion=max(intrusion,1000*(min(0,prior)-dist))
            if not park[i]:continue
            for view,c in camset.items():
                T=c['T_camera_cv_from_world'][i];fx,fy,cx,cy=c['K_fx_fy_cx_cy'][i];x,y,z=(V@T[:3,:3].T+T[:3,3]).T
                visi+=int(min(p.max() for p in (fx*x+cx*z,(640-cx)*z-fx*x,fy*y+cy*z,(360-cy)*z-fy*y,z-.015))>=0)
        details[s]=dict(hold_max=float(v[hold].max(initial=0)),hold_p95=float(np.percentile(v[hold],95)) if hold.any() else 0.,world_step_deg=float(rate),world_half_second_deg=float(half),twist=float(twist.max()),park_intrusions=visi,new_table_mm=float(intrusion))
    peak=max(x['peak_mm'] for x in qa.values())
    report=dict(key=k,peak=peak,local_excess=ex,native_axis_excess=ax,sides=details,frames=n,worker=hashlib.sha256((dst/'worker.npz').read_bytes()).hexdigest())
    report['ok']=bool(peak<=10 and ex<=.085 and ax<=.1 and all(v['hold_max']<=5 and v['hold_p95']<=3 and v['world_step_deg']<=7.05 and v['world_half_second_deg']<=72.05 and v["twist"]<=90.02 and not v['park_intrusions'] and v['new_table_mm']<=3 for v in details.values()))
    write(dst/'check.json',report);print(json.dumps(report),flush=True)
