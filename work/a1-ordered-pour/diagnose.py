from plan import *
for k in KEYS:
    c=context_for(k);d=folder/V/k;f=c['f'];sk=c['sk'];p0=c['p'];z=np.load(d/'worker.npz');M=fk(z['local'][f:f+1],prior['parents'],z['world_transform'])[0];p=sk.points(M);print(k,'areas before',sample(c,sk.points(c['g0']),f)[4:].round(), 'after',sample(c,p,f)[4:].round(),'cross',crossings(p,sk,M,c['s']),flush=True)
