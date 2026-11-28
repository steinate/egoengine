from pathlib import Path
from PIL import Image,ImageOps
import sys,shutil
source,dest=map(Path,sys.argv[1:])
dest.mkdir(parents=True,exist_ok=True)
shutil.copyfile(source/'rig.npz',dest/'rig.npz')
for suffix,name in [('dif','diffuse'),('norm','normal'),('gloss','roughness')]:
 p=next(source.rglob('*_'+suffix+'.jpg'))
 with Image.open(p) as im:
    im.thumbnail((4096,4096),Image.Resampling.LANCZOS)
    im=ImageOps.invert(im.convert('L')) if name=='roughness' else im.convert('RGB')
    im.save(dest/(name+'.jpg'),quality=93,subsampling=0)
