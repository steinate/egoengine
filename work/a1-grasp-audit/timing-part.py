def run_timing(r):
 k=r['key'];c=r['config'];meta=c['views'][r['recorded_view']]['input'];z=np.load(meta['worker']);g=fk(z['local'],prior['parents'],z['world_transform']);n=len(g);geo=Geometry(run,dict(meta,key=k));events=[]
 skins={s:Skin(run/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s) for s in 'LR'}
 for e in c['interaction_windows']:
    s=e['side'][0].upper();oth='L' if s=='R' else 'R';b=e.get('start',e.get('begin'));end=e.get('end_exclusive',e.get('end'));center=e.get('motion_onset',e.get('source_onset',b));center=min(end-1,max(b,center))
    ids=np.arange(max(0,b-75),min(end,center+90));world=np.array([skins[s].points(g[f])*.001 for f in ids]);peer=np.array([skins[oth].points(g[f])*.001 for f in ids]);vflag='vertex' in e
    gaps=[];pair=[];alt=[];ref=[]
    if vflag:
        st=Usd.Stage.Open(read(Path(meta['layout'])/'fit.json')['source']);attr=UsdGeom.Mesh(st.GetPrimAtPath('/root/model/triangles')).GetPointsAttr()
        for i,f in enumerate(ids):
            p=np.array(attr.Get(int(z['source_frame'][f])+1)[e['vertex']]);ref.append(p)
            ds=np.linalg.norm(world[i]-p,axis=-1);gaps.append(ds.min()*1000);pair.append(sorted(ds[j].min()*1000 for j in skins[s].tip)[1]);alt.append(1000*np.linalg.norm(peer[i]-p,axis=1).min())
        angles=np.zeros(len(ids)-5)
    else:
        tree,inv=surface(geo,e)
        if tree is None:
            tri,tr=inv;TT=tr;ref=tr[ids,:3,3]
        else:
            TT=np.linalg.inv(inv);w=skins[s].points(g[center]).mean(0)*.001;p=inv[center,:3,:3]@w+inv[center,:3,3]
            q=tree.compute_closest_points(tensor(p[None]),nthreads=1)['points'].numpy()[0]
            ref=(TT[ids,:3,:3]@q[:,None])[...,0]+TT[ids,:3,3]
        angles=Rotation.from_matrix(TT[ids[5:],:3,:3]@TT[ids[:-5],:3,:3].transpose(0,2,1)).magnitude()*180/np.pi
        for i,f in enumerate(ids):
            if isinstance(inv,tuple):
                coords=tri.reshape(-1,3)@tr[f,:3,:3].T+tr[f,:3,3];tree=objtree(coords,np.arange(len(coords)).reshape(-1,3));p=world[i];o=peer[i]
            else:p=world[i]@inv[f,:3,:3].T+inv[f,:3,3];o=peer[i]@inv[f,:3,:3].T+inv[f,:3,3]
            ds=tree.compute_distance(tensor(p),nthreads=1).numpy()*1000
            gaps.append(ds.min());pair.append(sorted(ds[j].min() for j in skins[s].tip)[1]);alt.append(tree.compute_distance(tensor(o),nthreads=1).numpy().min()*1000 if ds.min()>6 else 1e4)
    ref=np.array(ref);delta=ref[5:]-ref[:-5];distance=1000*(delta[:,2] if 'conveyor' in k else np.linalg.norm(delta,axis=1));move=np.r_[np.zeros(5,bool),(distance>1.5)|(angles>.8)]
    ranges1=runs(move,ids,3);near=np.minimum(gaps,alt);pair=np.array(pair)
    # Find a motion segment near the independently declared source grasp. If activity has no
    # observed stationary baseline or predates the window substantially, record uncertainty.
    relevant=[(a,bb) for a,bb in ranges1 if bb>=center-12 and a<min(end,center+55)]
    ev=dict(b=b,center=center,early=[],one=[],onset=None,notes='',window=[int(ids[0]),int(ids[-1])])
    if relevant:
        a,bb=relevant[0];ev['onset']=a
        rated=a>ids[0]+7 and a>=b-30 and a<=center+45
        # For a fabric sheet, several hands elsewhere on the sheet can propagate deformation.
        if not rated:ev['notes']='入窗时已运动或动作起点与标注不一致'
        if vflag:ev['notes']='布料采用被抓材料点，其他布区也可能带动该点'
        test=(ids>=a)&(ids<=min(bb,a+25));ev['min_gap_onset']=round(float(near[ids==a][0]),2)
        prior_window=(ids<a)&(ids>=a-6)
        if rated and not vflag and not np.any(near[prior_window]<6):
            ev['early']=runs(test&(near>10),ids,4)
        ev['one']=runs(test&(pair>8),ids,5)
    else:ev['notes']='未检出可归属的连续起动'
    events.append(ev)
 (root/'timing').mkdir(exist_ok=True);(root/'timing'/(k+'.json')).write_text(json.dumps(events))
for i,r in enumerate(rows):
 if i%lanes==lane:
    try:run_timing(r)
    except Exception:traceback.print_exc();print('FAILED',r['key'],flush=True)
os._exit(0)
