from model import *
k='pour_Baijiu_left_arm';c=context_for(k);sk=c['sk'];F=c['F'];from handle import gap
for v in ['ordered_pour','ordered_clear','ordered_smooth']:
 z=np.load(folder/v/k/'worker.npz');gg=fk(z['local'],prior['parents'],z['world_transform']);print(v)
 for f in range(68,82):
    p=sk.points(gg[f]);T=c['T'][f];q=(p*.001-T[:3,3])@T[:3,:3];nd=c['tree'].compute_signed_distance(tensor(q),nthreads=1,nsamples=3).numpy()*1000;sd=gap(material(c,f,p),F);n=nd.argmin();print(f,round(float(nd[n]),1),round(float(sd[n]),1),round(float(sd.min()),1),names[sk.bones[sk.coeff[n,:,3].argmax()]],end=' / ')
 print()
