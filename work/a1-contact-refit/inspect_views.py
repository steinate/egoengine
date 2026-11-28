"""Build review grids around the most informative contact or lift frame for each accepted clip."""
from media import *
root=cache/'visual';root.mkdir(exist_ok=True)
published=read(cache/'publication'/'selected.json')
best={k:cache/v['version'] for k,v in published.items() if v['updated']}
rows0=[(k,best[k]) for k in rows if k in best]
order={}
for i in range(0,len(rows0),6):
    im=Image.new('RGB',(1080,6*132),'#f5f4ed');draw=ImageDraw.Draw(im)
    for j,(k,d) in enumerate(rows0[i:i+6]):
        qa=read(d/'review'/k/'checked.json');s=qa['sample_frames']
        a=read(audit/'result'/(k+'.json'))['events'][0];b=a['b'];f=s[min(range(len(s)),key=lambda ix:abs(s[ix]-(b+(a['end']-b)*.28)))]
        if k=='pick_the_package_on_conveyor':f=406
        if k=='sort_the_rubbish_1l2r':f=432
        if k=='heat_the_food_in_the_microwave':f=116
        clips=[orig/'videos'/(k+'.mp4'),d/'review'/k/'triplet.mp4'];y=j*132
        draw.text((2,y),f'{k}    F{f}   baseline (left) | refit (right)',fill='black')
        for l,clip in enumerate(clips):
            b=frames(clip,[f],960)[0];im.paste(Image.fromarray(b[:,320:]).resize((515,114)),(l*540,y+16))
        order[k]=dict(frame=int(f),version=d.name,hash=qa['hash'])
    im.save(root/f'group-{i//6:02}.jpg',quality=88)
(root/'index.json').write_text(json.dumps(order))
