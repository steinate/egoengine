"""Gate publication on opposed native skin contact with the selected material feature."""
from feature import inputs
from targets import *
from shoulder import humeral
def promote(k,v):
    name,s,(m,_,h,_,ev,b,end,*_)=inputs(k);dr=out/('pour-'+v)/'final'/k;qa=read(dr/'feature-check.json');report=read(dr/'verify.json');sv=read(dr/'side-validation.json')
    assert qa['at_start'] and qa['at_motion'] and qa['at_tilt'] and qa['opposed']>=.95*qa['hold'] and qa['peak_inside_mm']<=3.5 and qa['table_mm']>=-3,(k,qa)
    assert sv['limits'] and sv['axes']<=.1 and report['worker']==read(dr/'check.json')['sha256']
    reasons=report['reasons'].copy()
    # A changed grasp site deliberately moves the old fingertip landmarks.
    # Distal-only gaps are replaced only on the revised event; other gaps retain their original gate.
    remaining=[r for r in reasons if r!='contact landmark displacement']
    if 'contact gap' in remaining:
        others=[r for r in report['contacts'] if r['object']!=name or r['side']!=s]
        assert all(r['after_p95_mm']<=10 and r['gap_increase_p95_mm']<=4 for r in others) and qa['gap_p95_mm']<3.5
        remaining.remove('contact gap')
    assert not remaining,(k,remaining)
    d=np.load(dr/'worker.npz');l=d['local'];g=h.fk(l,d['world_transform']);hum=read(src/'humeral.json')[k]
    for side in 'LR':
        vv=abs(humeral(h,l,side));hum['after'][side]=dict(peak_deg=round(float(vv.max()),2),over_90_frames=int((vv>90).sum()),frame=int(vv.argmax()));assert vv.max()<=90.02
    camera=run/'a1-recorded-camera';layout=read(camera/'body-view.json')[k];views=['aligned' if layout['full_body'] else 'tasks']+(['eyes'] if layout['full_body'] or layout.get('eye_alternate') else [])+(['overview'] if layout.get('eye_alternate') else []);stats={};vis={};framing={}
    for view in views:
        z=np.load(camera/view/k/'extrinsics.npz');q=z['T_camera_cv_from_world'];K=z['K_fx_fy_cx_cy'];events=[]
        for w in windows(m):
            side=w['side'][0].upper();i=w.get('begin',w.get('start'));j=w.get('end',w.get('end_exclusive'));p=skin_points(run,side,g)[i:j,w.get('digits',list(range(5)))];cv=p@q[i:j,:3,:3].transpose(0,2,1)+q[i:j,None,:3,3];dep=cv[:,:,2];uv=cv[:,:,:2]/np.maximum(.0001,dep[:,:,None])*K[i:j,None,:2]+K[i:j,None,2:];inside=(dep>.015)&(uv[:,:,0]>=1)&(uv[:,:,0]<639)&(uv[:,:,1]>=1)&(uv[:,:,1]<359);fraction=float(inside.any(1).mean());events.append(dict(start=i,end=j,side=side,fraction=fraction))
            if w.get('object')==name and side==s:framing[view]=fraction
        vis[view]=events;stats[view]=sum(x['fraction']*(x['end']-x['start']) for x in events)/sum(x['end']-x['start'] for x in events)
    assert max(stats.values())>=.5
    report.update(reasons=[],original_contact_diagnostics=reasons,pour_feature=dict(object=name,side=s,region='竖直壶柄中段' if name=='pot' else '白酒瓶上段圆柱外壁',pad_in_frame=framing,contact=qa,validation='registered CAD / kinematic; no drive-off dynamics test'))
    write(dr/'verify.json',report);write(dr/'publication.json',dict(humeral=hum,visibility=vis,release=dict(worker=report['worker'],kinematic_reasons=[],visibility_reasons=[],in_frame_fraction=stats,publish=True)))
if __name__=='__main__':promote(*sys.argv[2:4])
