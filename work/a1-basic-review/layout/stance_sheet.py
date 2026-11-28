"""Independent orthographic front/side inspection of the solved anatomical landmarks."""
import json,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent/'human41'))
from human_control import Human
h=Human()
rows=json.loads((base/'tasks.json').read_text())
for chunk in range((len(rows)+7)//8):
    image=Image.new('RGB',(840,202*min(8,len(rows)-8*chunk)),'#eef3f3');draw=ImageDraw.Draw(image)
    for ri,r in enumerate(rows[chunk*8:chunk*8+8]):
        folder=base/r['key'];fit=json.loads((folder/'fit.json').read_text());w=np.load(folder/'worker.npz')
        h.world=w['world_transform'];g=h.fk(w['local'][len(w['local'])//2]);hip=g[h.idx('Hip'),:3,3]
        right=np.array(fit['right']);forward=np.cross([0,0,1],right);z0=hip[2]-.95
        for col,v in enumerate([right,forward]):
            def xy(pt):return (int(col*420+205+(pt-hip)@v*90),int(ri*202+186-(pt[2]-z0)*90))
            for name_list in [['Hip','Waist','Spine01','Spine02','NeckTwist01','Head']]+[[s+'_'+j for j in ['Thigh','Calf','Foot']] for s in 'LR']+[[s+'_'+j for j in ['Upperarm','Forearm','Hand','Index3']] for s in 'LR']:
                pts=[xy(g[h.idx(j),:3,3]) for j in name_list];draw.line(pts,fill='#203b44',width=3)
                for x,y in pts:draw.ellipse((x-2,y-2,x+2,y+2),fill='#1e7185')
            draw.line([xy(hip-[0,0,.85]),xy(hip+[0,0,.85])],fill='#a9c1be',width=1)
            c=np.array(fit['table_corners']);vs=sorted(xy(q) for q in c);draw.line((vs[0],vs[-1]),fill='#a37341',width=2)
        draw.text((8,202*ri+5),r['key']+'    front / side',fill='black')
    image.save(base/('stance-'+str(chunk)+'.jpg'),quality=88)
