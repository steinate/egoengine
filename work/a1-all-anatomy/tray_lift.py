"""Simulate the tray and both independent 100-g cubes with only the native hands actuated."""
from tray_rim import *
from tray_payload import Payload,module as physics
def scene(c,x):
    start=c.a-46;ff=np.arange(start,c.b);T=c.O[ff];p=np.load(c.probe);mass=read(old_archive/'asset_mass'/(c.key+'.json'))['values'];geo={k:p[k] for k in p if k.startswith('obj_')};v=np.concatenate(list(geo.values()));table=(v@T[0,:3,:3].T+T[0,:3,3])[:,2].min()
    geo.update(T=T,b=np.array(c.ev['motion_onset']-start),e=np.array(len(ff)),mass=np.array(mass['place_object']['bodies'][0]['mass_kg']),table=np.array(table))
    g=fk(x[ff],parents,c.z['world_transform']);pieces={}
    for s in 'LR':
        obj=Cube(c.key,s);probe=np.load(obj.probe);pieces['block'+s]=(obj.O[ff],[probe[k] for k in probe if k.startswith('obj_')],mass[obj.ev['object']]['bodies'][0]['mass_kg'])
        sk=obj.sk;v=whole_skin(g,sk);dom=sk.bones[sk.coeff[:,:,3].argmax(1)]
        for suff in ['Hand',*[d+str(j) for d in DIGITS for j in (1,2,3)]]:
            name=s+'_'+suff;part=v[:,dom==names.index(name)];pos=part.mean(1);dv=part-pos[:,None];ref=dv[c.a-start+1];U,_,V=np.linalg.svd(ref.T@dv);U[:,:,-1]*=np.linalg.det(U@V)[:,None]
            geo['after_g_'+name]=ref[ConvexHull(ref).vertices];geo['after_pos_'+name]=pos;geo['after_rot_'+name]=tr(U@V)
    return geo,pieces
def trial(c,geo,pieces,force,nohand=False):
    m=dict(geo);ff=np.arange(len(m['T']));w=ease((ff-m['b']+15)/13)
    for s,sign in [('L',-1),('R',1)]:
        n=m['T'][:,:3,0]*sign
        for d in DIGITS:m['preload_'+s+'_'+d+'3']=n*w[:,None]*force*(1 if d=='Thumb' else -.3)
    if nohand:m={k:(v+[3,0,0] if k.startswith('after_pos_') else v) for k,v in m.items()}
    pay=Payload(pieces);r=physics.simulate(m,mu=.65,stage='full',payload=pay);cargo=pay.summary()
    # The supports may switch from the tray floor to the other cube in a stack.
    passed=r['passed'] and all(v['rise_mm']>50 and v['last_supports'] and v['max_position_error_mm']<25 and v['support_fraction']>.94 for v in cargo.values())
    return dict(passed=bool(passed),tray=r,cargo=cargo,preload_N=force)
