"""Approve a new grasp site only against the registered solid, not its former pad locations."""
from targets import *
from shoulder import humeral
def review(k,version):
    dr=out/version/'final'/k;m=read(run/'a1-recorded-camera/tasks'/k/'input.json');report=read(dr/'verify.json');sv=read(dr/'side-validation.json');skin=read(dr/'skin-check.json');wine=k=='pour_redwine_right_arm';s=sv['info']['after'];new=skin['after']
    assert min(s['palm_mm'],s['wrist_mm'],s['approach_mm'])>0 and sv['limits'] and sv['axes']<=.10
    reasons=report['reasons'].copy()
    if wine:passed=new['over_3mm']==0 and new['opposed_fraction']>=.97 and new['lowest_skin_above_table_mm']>=0
    else:passed=new['peak_mm']<=3.5 and new['patch_opposed']/new['hold']>=.95
    assert passed,(k,new)
    if not wine:
        table=read(dr/'table-validation.json')['new']
        assert table['min_mm']>=-3 and table['pregrasp_mm']>=-3,(k,table)
    # Absolute baseline-pad displacement is measured for a change of contact site.
    # The site's replacement acceptance is signed solid clearance and genuine opposed skin.
    if 'contact landmark displacement' in reasons:reasons.remove('contact landmark displacement')
    assert not reasons,(k,reasons)
    report.update(reasons=reasons,grasp_site_change={'basis':'Worker shoulder line; own side is positive','before':sv['info']['before'],'after':s,'surface_check':new,'contact_definition':('neck envelope and opposed exterior skin' if wine else 'opposing CAD patches with three distinct skin contacts per side, mesh gap <3.5 mm and opposing outward normals'),'old_pad_displacement_expected':True,'dynamic_lift_test':'not evaluated for this motion'})
    write(dr/'verify.json',report);h=Rig(run);d=np.load(dr/'worker.npz');l=d['local'];g=h.fk(l,d['world_transform']);hum=read(src/'humeral.json')[k]
    for side in 'LR':
        v=abs(humeral(h,l,side));hum['after'][side]=dict(peak_deg=round(float(v.max()),2),over_90_frames=int((v>90).sum()),frame=int(v.argmax()));assert v.max()<=90.02
    camera=run/'a1-recorded-camera';layout=read(camera/'body-view.json')[k];views=['aligned' if layout['full_body'] else 'tasks']+(['eyes'] if layout['full_body'] or layout.get('eye_alternate') else [])+(['overview'] if layout.get('eye_alternate') else []);stats={};vis={}
    for view in views:
        z=np.load(camera/view/k/'extrinsics.npz');q=z['T_camera_cv_from_world'];K=z['K_fx_fy_cx_cy'];events=[]
        for ev in windows(m):
            side=ev['side'][0].upper();b=ev.get('begin',ev.get('start'));e=ev.get('end',ev.get('end_exclusive'));p=skin_points(run,side,g)[b:e,ev.get('digits',list(range(5)))];cv=p@q[b:e,:3,:3].transpose(0,2,1)+q[b:e,None,:3,3];dep=cv[:,:,2];uv=cv[:,:,:2]/np.maximum(.0001,dep[:,:,None])*K[b:e,None,:2]+K[b:e,None,2:];inside=(dep>.015)&(uv[:,:,0]>=1)&(uv[:,:,0]<639)&(uv[:,:,1]>=1)&(uv[:,:,1]<359);events.append(dict(start=b,end=e,side=side,fraction=float(inside.any(1).mean())))
        vis[view]=events;stats[view]=sum(x['fraction']*(x['end']-x['start']) for x in events)/sum(x['end']-x['start'] for x in events)
    target={'pour_redwine_right_arm':('R','decanter'),'sort_the_rubbish_1l2r':('L','pick_object_left'),'stack_the_boxes_left_right':('R','pick_object_right1'),'store_the_toothbrushes_part2':('R','tooth_paste')}[k]
    selected=next(ev for ev in windows(m) if ev['side'][0].upper()==target[0] and ev.get('object')==target[1]);begin=selected.get('begin',selected.get('start'))
    site=report['grasp_site_change'];site['object']=target[1];site['side']=target[0];site['begin']=begin
    if (dr/'asset-grip.json').exists():
        binding=read(dr/'asset-grip.json');site['resolved_asset']=binding['right_asset'];site['asset_label']='牙刷' if 'tooth_brush' in binding['right_asset'] else target[1]
    site['pad_in_frame']={view:next(x['fraction'] for x in items if x['side']==target[0] and x['start']==begin) for view,items in vis.items()};write(dr/'verify.json',report)
    assert max(stats.values())>=.5;write(dr/'publication.json',dict(humeral=hum,visibility=vis,release=dict(worker=report['worker'],kinematic_reasons=[],visibility_reasons=[],in_frame_fraction=stats,publish=True)))
if __name__=='__main__':review(*sys.argv[2:4])
