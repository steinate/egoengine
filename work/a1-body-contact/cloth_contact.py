"""Bring the right thumb and index pad onto the original material point with a bounded shoulder glide."""
from close_digits import *
from qualify_digit_fit import certify

def fit(k,number):
    src=root/'final'/k;dst=root/'digit-fits'/str(number)/k;cfg=read(src/'source-config.json')
    d=dict(np.load(src/'worker.npz'));g=h.fk(d['local'],d['world_transform'])
    meta=cfg['views'][cfg['default_view']]['input'];cloth=Usd.Stage.Open(read(Path(meta['layout'])/'fit.json')['source'])
    attrib=UsdGeom.Mesh(cloth.GetPrimAtPath('/root/model/triangles')).GetPointsAttr()
    audit=[]
    for e,m in zip(cfg['interaction_windows'],read(src/'grasp.json')['events']):
        if m['two_p95_mm']<=8:continue
        s=m['side'];b=m['begin'];z=m['end'];skin=np.load(run/'a1-joint-replan'/('skin-'+s+'.npz'))
        target=np.array([attrib.Get(int(i)+1)[e['vertex']] for i in d['source_frame'][b:z]])
        shift=np.zeros_like(target)
        for _ in range(12):
            pts=[]
            for digit in ('Thumb','Index'):
                verts=skin_points(run,s,g[b:z],np.where(skin['dom']==h.idx(s+'_'+digit+'3'))[0])+shift[:,None]
                ids=np.linalg.norm(verts-target[:,None],axis=2).argmin(1)
                pts.append(verts[np.arange(len(ids)),ids])
            shift+=(target-np.mean(pts,axis=0))*.75
            shift*=np.minimum(1,.021/np.maximum(np.linalg.norm(shift,axis=1),1e-10))[:,None]
        frames=np.arange(len(g));w=np.clip(np.minimum(frames-b+30,z+29-frames)/30.,0,1)
        move=gaussian_filter1d(np.stack([np.interp(frames,np.arange(b,z),v) for v in shift.T],1),3,axis=0)*(w*w*(3-2*w))[:,None]
        j=h.idx(s+'_Clavicle');d['local'][:,j,:3,3]+=(g[:,h.parents[j],:3,:3].transpose(0,2,1)@move[...,None])[:,:,0]
        audit.append(dict(side=s,material_vertex=e['vertex'],max_mm=float(np.linalg.norm(move,axis=1).max()*1000)))
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),cloth_registration=audit))
    inspect(k,dst/'worker.npz','audits/'+str(number));check(k,dst,number);inspect_grasp(k,dst);certify(k,number)
if __name__=='__main__':fit(sys.argv[1],int(sys.argv[2]))
