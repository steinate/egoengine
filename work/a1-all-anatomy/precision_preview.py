"""CPU native-mesh diagnostic only; final review still requires calibrated Isaac views."""
from precision_contact import *
from free_load import old_archive,ConvexHull
from PIL import Image,ImageDraw


def preview(k,seed):
    c=Precision(k,0);out=dest/'affordance-review'/k;cf=dict(np.load(out/(seed+'.npz')))
    skin=np.load(A/'a1-slender-grip/a1-slender-grip'/('skin-'+c.s+'.npz'))
    native=c.sk.points(fk(rest[None],parents,np.eye(4))[0])
    v,sh,B=c.shape(cf['parameters']);v=v@cf['M'][:3,:3].T+cf['M'][:3,3]*1000
    faces=skin['tri'];points=[v*.001];tris=[faces];tags=[np.ones(len(faces),np.uint8)]
    arc=np.load(next(old_archive.glob('airborne/*/'+k+'/0/probe.npz')))
    for name in arc:
        if name.startswith('obj_'):
            cloud=arc[name];faces=ConvexHull(cloud).simplices
            tris.append(faces+sum(map(len,points)));points.append(cloud);tags.append(np.full(len(faces),2,np.uint8))
    V=np.concatenate(points);F=np.concatenate(tris).astype(np.int32);kind=np.concatenate(tags)
    lib=ct.CDLL('/tmp/a1-native-raster.so');P=ct.c_void_p
    lib.draw.argtypes=[P,P,P,ct.c_int,P,P,P,P]
    K=np.array([650.,650.,320.,180.]);canvas=Image.new('RGB',(1280,390),'#eef0ed')
    center=(V.min(0)+V.max(0))*.5
    for view,direction in enumerate(([1,-1,.65],[-1,-.5,1.])):
        forward=-unit(np.array(direction));right=unit(np.cross(forward,[0,0,1]));down=np.cross(forward,right)
        Q=np.stack([right,down,forward],1);eye=center-forward*.48;verts=np.ascontiguousarray((V-eye)@Q)
        normal=unit(np.cross(verts[F[:,1]]-verts[F[:,0]],verts[F[:,2]]-verts[F[:,0]]))
        light=unit(np.array([-.4,-.5,-1]));shade=.35+.65*abs(normal@light)
        color=np.where(kind==1,(shade*180).astype(np.uint8),220+(shade*25).astype(np.uint8))
        depth=np.zeros((360,640),np.float32);ids=np.zeros((360,640),np.uint8);hand=depth.copy()
        lib.draw(verts.ctypes.data,F.ctypes.data,color.ctypes.data,len(F),K.ctypes.data,depth.ctypes.data,ids.ctypes.data,hand.ctypes.data)
        palette=np.full((256,3),[238,240,237],np.uint8)
        for j in range(1,181):palette[j]=np.array([230,170,125])*j/180
        for j in range(220,246):palette[j]=[35+(j-220)*2]*3
        canvas.paste(Image.fromarray(palette[ids]),(view*640,30))
    ImageDraw.Draw(canvas).text((12,8),k+' / '+seed+' / NATIVE GEOMETRY DIAGNOSTIC',fill='black')
    canvas.save(out/(seed+'-diagnostic.jpg'))
    print(out/(seed+'-diagnostic.jpg'))

if __name__=='__main__':preview(*sys.argv[1:])
