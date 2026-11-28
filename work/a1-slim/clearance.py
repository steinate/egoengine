from pinch import *
def check(k,version="planes_final"):
    dest=ROOT/version/'final'/k;cfg=read(dest/'pinch.json');base,c,T,pts=geometry(k);b,e=c['begin'],c['end'];h=Rig(RUN);s=c['side'];lo,hi=np.array(cfg['surface_targets_m'])[:,1].min()-.013,np.array(cfg['surface_targets_m'])[:,1].max()+.013
    # Estimate interior distance on measured cross sections only. Scan-level holes make a global signed distance ambiguous.
    y=np.linspace(lo,hi,51);sections=[shaft(pts,v) for v in y];center=np.stack([v[0] for v in sections]);radius=np.stack([v[1] for v in sections])
    m=read(RUN/'a1-recorded-camera/tasks'/k/'input.json');corn=np.array(read(Path(m['layout'])/'fit.json')['table_corners']);result={}
    for name,f in [('before',base/'worker.npz'),('after',dest/'worker.npz')]:
        z=np.load(f);g=h.fk(z['local'],z['world_transform']);pen=[];tab=[]
        for t in np.array_split(np.arange(len(g)),35):
            p=skin_points(RUN,s,g[t],slice(None));mask=(p[:,:,:2]>=corn[:,:2].min(0)).all(2)&(p[:,:,:2]<=corn[:,:2].max(0)).all(2);tab.extend(np.where(mask,corn[0,2]-p[:,:,2],-1).max(1)*1000);q=(p-T[t,None,:3,3])@T[t,:3,:3];v=q[:,:,1];dx=q[:,:,0]-np.interp(v,y,center[:,0]);dz=q[:,:,2]-np.interp(v,y,center[:,2]);rx=np.interp(v,y,radius[:,0]);rz=np.interp(v,y,radius[:,1]);depth=(1-np.hypot(dx/rx.clip(.001),dz/rz.clip(.001)))*np.minimum(rx,rz)
            pen.extend(np.where((v>=lo)&(v<=hi),depth,0).max(1)*1000)
        result[name]=dict(shaft_inside_peak_mm=round(float(np.max(pen[b:e])),2),shaft_inside_p95_mm=round(float(np.quantile(pen[b:e],.95)),2),table_inside_peak_mm=round(max(0,float(np.max(tab))),2),peak_table_frame=int(np.argmax(tab)))
    write(dest/'clearance.json',result);print(k,result)
if __name__=='__main__':check(*sys.argv[1:])
