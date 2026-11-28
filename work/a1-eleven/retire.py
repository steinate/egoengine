"""Replace only colliding idle/approach poses with a smooth bridge through measured safe poses."""
from fit_surface import *
def solve(k):
    row=next(r for r in rows if r['key']==k);v=row['recorded_view'];m=row['config']['views'][v]['input']
    parent=run/read(root/'keys.json')[k];src=parent/'smooth'/k/'worker.npz';z=dict(np.load(src));x=z['local'].copy();n=len(x)
    cfg=read(src.with_name('config.json'));rep=read(parent/'body'/(k+'.json'));save={};recipe=[]
    for s in 'LR':
        keep=np.ones(n,bool)
        for ev in cfg['interaction_windows']:
            if ev['side'][0].upper()==s:keep[max(0,ev.get('start',ev.get('begin'))-7):ev.get('end_exclusive',ev.get('end'))+7]=False
        bad=np.zeros(n)
        for part,log in rep.items():
            if part[0]==s:
                for a,b in log['ranges']:bad[a:b+1]=1
        bad=maximum_filter1d(bad,31)*keep
        for a,b in runs(bad.astype(bool),np.arange(n)):
            l=max(0,a-1);r=min(n-1,b+1);t=np.arange(l,r+1);w=np.linspace(0.,1.,len(t));w=w**3*(10+w*(-15+6*w))
            js=[j for j,v in enumerate(names) if v.startswith(s+'_') and (v[2:] in ('Upperarm','Forearm','Hand','Clavicle') or v[2:-1] in ('Thumb','Index','Mid','Ring','Pinky'))]
            for j in js:
                old=x[:,j,:3,:3].copy();left=old[r] if a==0 else old[l];right=old[l] if b==n-1 else old[r]
                x[t,j,:3,:3]=left@Rotation.from_rotvec(w[:,None]*Rotation.from_matrix(left.T@right).as_rotvec()).as_matrix()
            recipe.append(dict(side=s,frame_range=[int(l),int(r)],source_frames=[int(r if a==0 else l),int(l if b==n-1 else r)],blend='minimum jerk'))
        save[s]=bad
    write_task(row,src,cfg,z,x,np.load(m['worker'])['local'],recipe,save)
for k in jobs:solve(k)
