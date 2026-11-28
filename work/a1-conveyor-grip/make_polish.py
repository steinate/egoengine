"""Build a second solving pass using the same differentiable Worker skin and joint limits."""
from pathlib import Path
root=Path(__file__).parent;s=(root/'solve.py').read_text()
s=s.replace("data=dict(np.load(meta['worker']))","previous=ROOT/'carry'/key\n    data=dict(np.load(previous/'worker.npz'))")
s=s.replace("ROOT/'fitted'/key","ROOT/'polished'/key")
s=s.replace("config['events'].append(ev)","ev.update({k:v for k,v in read(previous/'config.json')['events'][len(config['events'])].items() if k.startswith('transport_')});config['events'].append(ev)")
s=s.replace("edge,out,tan,normal,basis,center,hull=make_edge(objects,row,g,sk,palm,pads)","ref=read(previous/'config.json')['events'][len(config['events'])];edge,out,tan,normal=[np.asarray(ref[k]) for k in ('point_edge_local_mm','outward_local','tangent_local','thumb_face_normal')]")
a=s.index('            loss=6*mx.')
b=s.index('            for j in range(1,4):',a)
s=s[:a]+'''            loss=55*mx.square().mean()+.8*mx.amax().square()+35*pen.square().mean()
            # Keep the stable material-point posture, with extra freedom near the relevant surfaces.
            loss+=.045*(xyz-oldxyz).square().mean()
            for j,ids in enumerate(parts[:count]):
                x=xyz[:,ids];diff=(x-targets[:,j,None]).norm(dim=-1)
                if isbag:
                    near=(ds[:,ids]-.50).abs().topk(18,largest=False).values
                    loss+=3.0*(near.square().mean(1)*hold).mean()
                else:
                    # Pick inward-facing distal vertices near the desired face, then keep
                    # them on that side of the thin sheet (signed offset along its normal).
                    offset=x-targets[:,j,None];height=(offset*nv).sum(-1)
                    planar=(offset-height[:,:,None]*nv).norm(dim=-1)
                    side_cost=height.square()+.05*planar.square()+1.5*(ds[:,ids]-.35).square()
                    loss+=(8 if j<2 else 3)*(side_cost.topk(6,largest=False).values.mean(1)*hold).mean()
            if isbag:
                ids=parts[-1];x=xyz[:,ids];gaps=ds[:,ids]
                # Demand broad palm and finger patches. Saturating attraction avoids driving
                # the middle of the hand through the parcel to reach distal palm vertices.
                near=(gaps-.4).abs().topk(52,largest=False).values
                loss+=17*(near.square().mean(1)*hold).mean()
                weights=tensor(area[palm]);coverage=(torch.exp(-((gaps-.15)/2.2).square())*weights).sum(1)
                loss+=.00032*((1450-coverage).relu().square()*hold).mean()
            active=xyz[:,torch.cat(parts[:count])];holdbody=active[b-start:]
            loss+=70*holdbody.diff(dim=0).square().mean()+2*(holdbody[10:]-holdbody[:-10]).square().mean()
''' + s[b:]
s=s.replace('loss+=2.5*(proj','loss+=30*(proj').replace('loss+=9*dp','loss+=85*dp').replace('loss+=8*dp','loss+=70*dp')
s=s.replace('opt=torch.optim.Adam([delta,separation],lr=.012)','opt=torch.optim.Adam([delta,separation],lr=.0045)')
s=s.replace("steps=int(os.environ.get('CONVEYOR_STEPS','680'))","steps=int(os.environ.get('CONVEYOR_STEPS','950'))")
s=s.replace("delta.copy_(torch.maximum(dlow,torch.minimum(dhi,delta)))","delta.copy_(torch.maximum(dlow,torch.minimum(dhi,delta)).clamp(-.30,.30))")
s=s.replace("config['worker_sha256']=sha(outdir/'worker.npz')","config['transport_solver_sha256']=read(previous/'config.json')['transport_solver_sha256'];config['base_solver_sha256']=sha(ROOT/'solve.py');config['worker_sha256']=sha(outdir/'worker.npz')")
(root/'polish.py').write_text(s)
