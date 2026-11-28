"""Inspect both contact surfaces, material tracking, body motion and the supporting table."""
from cloth_arm import *
from scipy.sparse import csr_matrix
def assess(c,x):
    g=fk(x,parents,c.W);mm=motion(g,x);events=[];out={};edge=c.edge
    for s in 'LR':
        lm,bad=limits(x,g,s);js=[*jids(s),*finger_bones(s).ravel()];rates={names[j]:round(peakrot(x[:,j,:3,:3]),3) for j in js}
        sk=skins[s];hit=hits_all(g,sk);pts=whole_skin(g,sk);inside=(pts[:,:,0]>=c.edge['table'][:,0].min())&(pts[:,:,0]<=c.edge['table'][:,0].max())&(abs(pts[:,:,1])<.6)
        fl=np.where(inside,pts[:,:,2]-c.top,1.).min(1)
        out[s]=dict(joints=lm,bad=int(bad.sum()),cross=int(np.count_nonzero(hit)),peak_steps=rates,**mm[s],table_depth_mm=round(max(0,float(-fl.min()*1000)),2),table_frame=int(fl.argmin()))
        j=0
        for ev in c.row['events']:
            if ev['side']!=s:continue
            a,b=ev['start'],ev['end_exclusive'];lab='_'+s+str(j);j+=1;track=edge['point'+lab][a:b]
            pair=pts[a:b,c.hand[s]['vertices']];mid=pair.mean(1);err=np.linalg.norm(mid-track,axis=1)*1000;each=np.linalg.norm(pair-track[:,None],axis=2)*1000
            surface=edge['surface'+lab][a:b];face=edge['faces'+lab];normal=unit(np.cross(surface[:,face[:,1]]-surface[:,face[:,0]],surface[:,face[:,2]]-surface[:,face[:,0]]).sum(1))
            proj=((pair-track[:,None])*normal[:,None]).sum(2)*1000
            events.append(dict(side=s,begin=a,end=b,vertex=int(edge['id'+lab]),source_vertex=ev['vertex'],two_pads_within_4mm=int((each.max(1)<=4).sum()),opposite_sides=int((proj.prod(1)<0).sum()),frames=b-a,mid_p95_mm=round(float(np.percentile(err,95)),2),mid_max_mm=round(float(err.max()),2),worst=a+int(err.argmax())))
    pelvis=g[:,names.index('Pelvis'),:3,3];pel=(np.ptp(pelvis,axis=0)*1000).round(2).tolist()
    return out,events,pel
def summary(info,ev,pel):
    print('pelvis',pel,[(e['side'],e['vertex'],e['mid_p95_mm'],e['mid_max_mm'],e['opposite_sides'],e['frames']) for e in ev],flush=True)
    for s,q in info.items():print(s,[(k,v) for k,v in q['joints'].items() if v['frames']][:5],q['cross'],q['table_depth_mm'],q['table_frame'],max(q['peak_steps'].items(),key=lambda t:t[1]),q['wrist_speed_peak_mm_frame'],q['wrist_accel_peak_mm_frame2'],flush=True)
if __name__=='__main__':
    c=Fold(sys.argv[1]);x=c.stance(*[float(q) for q in sys.argv[2:]])
    for s in 'LR':c.side(x,s,[0,0,2,-2])
    x=x.astype(c.old.dtype);np.savez_compressed(c.o/'worker.npz',**dict(c.z,local=x));q,e,pel=assess(c,x);summary(q,e,pel)
