"""Screen full native skin intersections and whole-clip motion before rendering a handle grasp."""
from kettle_motion import *
import view_audit,shutil
def candidates(c):
    bank=dict(np.load(c.out/os.environ.get('KETTLE_BANK','bank.npz')));n=len(bank['M']);x=np.repeat(c.z['local'][c.a:c.a+1],n,axis=0)
    x[:,c.ids,:3,:3]=bank['shape'];g=fk(x,parents,c.z['world_transform']);hit=hits_all(g,c.sk)
    results=[]
    for i,(M,q) in enumerate(zip(bank['M'],bank['shape'])):
        v=(c.sk.points(g[i])-g[i,c.w,:3,3]*1000)@g[i,c.w,:3,:3]
        palm,inner,digits,thumb,depth=c.stat(v@M[:3,:3].T+M[:3,3]*1000)
        penalty=450*bool(hit[i])+35*max(0,depth-2)+75*(4-digits)+75*(1-thumb)+1.6*max(0,95-palm)-min(500,palm)*.035-inner*.008
        results.append((penalty,i,round(palm),round(inner),digits,thumb,round(depth,2),int(hit[i])))
    print('static',c.s,sorted(results)[:7],flush=True)
    return [(r,{n:v[r[1]] for n,v in bank.items()}) for r in sorted(results) if not r[-1]]
def screen(c):
    best=None;seen=set()
    for r,grip in candidates(c):
        if r[4]<2 or r[2]<12:continue
        for sig in [1.25,2.15,3.0]:
            os.environ['KETTLE_SIGMA']=str(sig);x=bake(c,grip);g=fk(x,parents,c.z['world_transform'])
            mask=hits_all(g,skins[c.s]);cross=np.flatnonzero(mask)
            # Keep a clear hand during entry and withdrawal. A neutral hand sits between the two grasps.
            if len(cross) and not mask[c.a:c.b].any():
                frame=np.arange(len(x));previous=x.copy();base=c.z['local']
                for a0,b0,closing in [(max(0,c.a-68),c.a,True),(c.b-1,min(len(x)-1,c.b+39),False)]:
                    if not mask[a0:b0+1].any():continue
                    ix=np.arange(a0,b0+1);t=(ix-a0)/(b0-a0);openpose=rest[c.ids,:3,:3];middle=ease(t/.45)[:,None,None,None];last=ease((t-.45)/.55)[:,None,None,None]
                    start=base[ix[0],c.ids,:3,:3] if closing else grip['shape']
                    end=grip['shape'] if closing else base[ix[-1],c.ids,:3,:3]
                    orientations=qslerp(np.broadcast_to(start,(len(ix),*start.shape)),openpose,middle)
                    x[ix[:,None,None],c.ids[None],:3,:3]=qslerp(orientations,end,last)
            after,stats=metrics(c,x);bad=sum(e['bad']+e['cross'] for e in after.values());lim=max(max(e['joints']['肘横移']['max']-8,e['peak_steps'][s+'_Hand']-4,max(e['peak_steps'].values())-6,e['wrist_speed_peak_mm_frame']-42,e['wrist_accel_peak_mm_frame2']-14) for s,e in after.items())
            score=1000*(bad+max(0,lim))+65*max(0,stats['max_depth_mm']-3)+25*(stats['frames']-stats['palm_inner_frames'])-min(400,stats['outer_palm_p05_mm2'])*.05-stats['inner_three_frames']*.52
            if best is None or score<best:
                best=score;print('candidate',c.s,r[1],sig,'bad',bad,'limit+',lim,'cross original',cross[:12],stats,flush=True)
                np.savez_compressed(c.out/'worker.npz',**dict(c.z,local=x.astype(c.z['local'].dtype)))
                np.savez_compressed(c.out/'grip.npz',**grip);(c.out/'selection.json').write_text(json.dumps(dict(index=r[1],sigma=sig,score=score,stats=stats)))
            if bad==0 and lim<=0 and stats['max_depth_mm']<=3.55 and stats['palm_inner_frames']==stats['frames'] and stats['inner_three_frames']>=.9*stats['frames'] and stats['outer_palm_p05_mm2']>55:return
        if len(seen)>=9:break
        seen.add(r[1])
if __name__=='__main__':screen(Kettle(sys.argv[1]))
