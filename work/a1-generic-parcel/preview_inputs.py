from pathlib import Path
import json,subprocess
from PIL import Image,ImageDraw
R=Path('/mnt/data/pengjiaqi/egoengine-workspace/run');D=R/'a1-generic-parcel';rows=json.loads((D/'input-results.json').read_text());ff=R.parent/'egoengine/work/robodojo-human/media-bin/ffmpeg'
sheet=Image.new('RGB',(960,320*(len(rows)+1)),'white');draw=ImageDraw.Draw(sheet)
for j,(ep,src,n) in enumerate([('reference_000020',Path('/sim-oss/gaoxing/InternData-A1/unzip/basic_lift2/pick_the_package_on_conveyor/videos/chunk-000/images.rgb.head/episode_000020.mp4'),462)]+[(x['episode'],Path(x['verification']['release_video']),x['frames']) for x in rows]):
 for i,frac in enumerate([.35,.65,.90]):
  out=D/f'{ep}-{i}.jpg';subprocess.run([str(ff),'-y','-loglevel','error','-ss',str(n/30*frac),'-i',str(src),'-frames:v','1','-vf','scale=320:280:force_original_aspect_ratio=decrease',str(out)],check=True)
  im=Image.open(out);sheet.paste(im,(i*320,j*320+25))
 draw.text((4,j*320+5),ep,fill='black')
sheet.save(D/'input-sheet.jpg')
