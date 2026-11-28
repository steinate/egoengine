"""Identify authored colour textures containing the ignition, flame, and stop symbols visible in raw RGB."""
from asset_identity import *
from PIL import Image,ImageDraw
from hashlib import sha256
items=[];records=[];seen=set()
for p in sorted((D/'meshes/hearth_left').glob('*.npz')):
    root=Path(str(np.load(p)['asset'])).parent;files=[f for f in (root/'Materials/Textures').glob('*') if f.name not in ('white.png','black.png','normal.png')];assets=[]
    for f in files:
        if f.suffix.lower() not in ('.jpg','.jpeg','.png'):continue
        im=Image.open(f).convert('RGB');dig=sha256(f.read_bytes()).hexdigest();assets.append(dict(file=f.name,sha256=dig,width=im.width,height=im.height))
        if dig in seen:continue
        seen.add(dig);im.thumbnail((250,200));items.append((p.stem,f.stem,im))
    records.append(dict(asset=p.stem,textures=assets))
d=HERE/'stove_heldout';(d/'textures.json').write_text(json.dumps(records))
sheet=Image.new('RGB',(760,230*((len(items)+2)//3)),(235,235,235));draw=ImageDraw.Draw(sheet)
for i,(name,texture,im) in enumerate(items):
    x=(i%3)*253;y=(i//3)*230;sheet.paste(im,(x,y+27));draw.text((x+3,y+5),name+' '+texture[:10],fill='black')
sheet.save(d/'decals.jpg');print('unique textures',len(items),flush=True)
