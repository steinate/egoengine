from pathlib import Path
p=Path(__file__).parent;s=(p/'solve.py').read_text()
s=s.replace("data=dict(np.load(meta['worker']))","previous=ROOT/'polished'/key\n    data=dict(np.load(previous/'worker.npz'))")
a=s.index('    config=dict(key=');b=s.index('        def geom(name)',a)
s=s[:a]+'''    config=read(previous/'config.json')
    outdir=ROOT/'final'/key;outdir.mkdir(exist_ok=True,parents=True)
    for row in config['events']:
        b,e=row['start'],row['end_exclusive'];side=row['side'];obj=row['object']
        field=objects/obj/'field.npz';ss=RUN/'a1-slender-grip'/f'skin-{side}.npz'
        sk=Skin(ss,prior,side);g=fk(local,h.parents,world)
        T,sd=field_data(field);sup=field_data(objects/row['support']/'field.npz') if row.get('support') else None
        collision=[]
        for f in range(b):
            v=sk.points(g[f]);sdmin=sd((v-T[f,:3,3]*1000)@T[f,:3,:3]).min()
            if sup:
                st,ssdf=sup;sdmin=min(sdmin,ssdf((v-st[f,:3,3]*1000)@st[f,:3,:3]).min())
            xy=(v-table[0]*1000)@(edges/lens[:,None]).T
            floor=np.maximum(np.maximum(-xy,xy-lens*1000).max(1),v[:,2]-table[0,2]*1000).min()
            if min(sdmin,floor)<-.1:collision.append(f)
        if not collision:continue
        start=max(0,min(collision)-12);stop=min(b,max(collision)+18)
        row['approach_correction_window']=[start,stop]
        frames=np.arange(start,stop);ind=torch.as_tensor(frames,device='cuda');N=len(frames)
''' +s[b:]
a=s.index('        count=5 if');b=s.index('        with torch.no_grad():\n            origv',a)
s=s[:a]+'''        origin=tensor(table[0]);axes=tensor(edges/lens[:,None]);length=tensor(lens)
        dd=[torch.as_tensor(np.unique(sk.faces[j]),device='cuda') for j in range(5)]
        wrist_id=a.ids[h.idx(side+'_Hand')]
'''+s[b:]
a=s.index('        opt=torch.optim.Adam');b=s.index('    np.savez_compressed',a)
s=s[:a]+'''        baseline=origv.detach();opt=torch.optim.Adam([delta,separation],lr=.004)
        blend=tensor(np.minimum(ease((frames-start+1)/7),ease((stop-frames)/7)))[:,None]
        for it in range(650):
            opt.zero_grad();q=qbase+delta*blend;v,gg=points(q)
            ds=sdf(v,shape)*1000
            gaps=[ds]
            xy=(v-origin)@axes.T;outside=torch.maximum(-xy,xy-length).amax(-1)
            gaps.append(torch.maximum(outside,v[...,2]-origin[2])*1000)
            if support is not None:gaps.append(sdf(v,support)*1000)
            loss=.16*((v-baseline)*1000).square().mean()+delta.square().mean()
            for gap in gaps:
                pp=(.35-gap.amin(1)).relu()
                loss+=38*pp.square().mean()+.6*pp.amax().square()
            for j in (1,2,3):
                js=[a.ids[h.idx(side+'_'+h.fingers[k]+'1')] for k in (j,j+1)]
                direction=F.normalize(gg[:,js[0],:3,3]-gg[:,js[1],:3,3],dim=1)
                direction=F.normalize(direction+(gg[:,wrist_id,:3,:3]@separation[:,j-1,:,None]).squeeze(-1),dim=1)
                proj=lambda ids:((v[:,ids]-gg[:,None,wrist_id,:3,3])*direction[:,None]).sum(-1)*1000
                loss+=3*(proj(dd[j+1]).amax(1)-proj(dd[j]).amin(1)+.5).relu().square().mean()
            loss+=3500*(delta*blend).diff(dim=0).square().mean()+2000*(delta*blend).diff(n=2,dim=0).square().mean()
            loss.backward();opt.step()
            with torch.no_grad():delta.copy_(torch.maximum(dlow,torch.minimum(dhi,delta)).clamp(-.27,.27))
            if it in (350,510,590):
                for group in opt.param_groups:group['lr']*=.48
        with torch.no_grad():local[frames[:,None],a.js,:3,:3]=(origR@a.rotations(qbase+delta*blend)).cpu().numpy()
        print(key,side,'approach corrected',start,stop,flush=True)
    config['approach_solver_sha256']=sha(__file__)
''' +s[b:];(p/'finish.py').write_text(s)
