"""Read every delivered pair and prepare small contact sheets for visual inspection."""
import io,subprocess,json,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image,ImageDraw,ImageStat
root=Path('/Users/steinate/Documents/Codex/artifacts/a1-recorded-camera')
scratch=root/'inspection';scratch.mkdir(exist_ok=True)
def sample(p):
 m=json.loads((p.parent/'input.json').read_text());n=m['frames']
 out=Image.new('RGB',(320,2*90+17),'white')
 for j,fraction in enumerate([.24,.69]):
  sample=min(n-1,int(n*fraction))
  proc=subprocess.run(['ffmpeg','-v','error','-threads','1','-ss',str(sample/30),'-i',str(p),'-vf','scale=320:90','-frames:v','1','-f','image2pipe','-c:v','png','pipe:1'],capture_output=True,check=True)
  a=Image.open(io.BytesIO(proc.stdout)).convert('RGB')
  for i in range(2):
   panel=a.crop((160*i,0,160*(i+1),90))
   if max(ImageStat.Stat(panel).stddev)<3:raise ValueError((m['key'],sample,'flat image'))
  out.paste(a,(0,17+j*90))
 ImageDraw.Draw(out).text((2,1),m['key'],fill='black')
 return out
if __name__=='__main__':
 flags=json.loads((root/'body-view.json').read_text())
 p=sorted(root/('aligned' if r['full_body'] else 'tasks')/k/'pair.mp4' for k,r in flags.items())
 p+=sorted(root/'eyes'/k/'pair.mp4' for k,r in flags.items() if r['full_body'] or r.get('eye_alternate'))
 p+=sorted(root/'overview'/k/'pair.mp4' for k,r in flags.items() if r.get('eye_alternate'))
 p=[movie for movie in p if movie.is_file()]
 with ThreadPoolExecutor(4) as pool:
  imgs=list(pool.map(sample,p))
 for i in range(0,len(imgs),12):
  page=Image.new('RGB',(3*320,4*197),'white')
  for j,im in enumerate(imgs[i:i+12]):page.paste(im,(j%3*320,j//3*197))
  page.save(scratch/f'pair-{i//12+1:02d}.jpg',quality=88)
 print('Two decoded samples in each of',len(imgs),'paired clips, both panels varied.')
