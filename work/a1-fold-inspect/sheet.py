"""Build the review sheet from real video frames and matching isolated renders."""
from pathlib import Path
import subprocess,io
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
release=Path.home()/'Documents/Codex/artifacts/a1-grasp-side/release/review/tasks'
font='/System/Library/Fonts/STHeiti Medium.ttc'
def ft(size):return ImageFont.truetype(font,size)
sheet=Image.new('RGB',(1476,707),'#f5f5f3');dr=ImageDraw.Draw(sheet)
for j,title in enumerate(['网页中的 Worker 画面','原设置 · 单独渲染 Worker','修正后 · 单独渲染 Worker']):
    dr.text((13+490*j,10),title,fill='#172820',font=ft(23))
for row,(k,title,i) in enumerate([('fold_short_shirts','叠短袖',110),('fold_short_pants','叠短裤',300)]):
    y=55+row*327;dr.text((13,y),f'{title}    第 {i} 帧    {i/30:.2f} 秒',fill='#254e45',font=ft(19));y+=34
    raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(release/k/'pair.mp4'),'-vf',f"select=eq(n\\,{i}),crop=640:360:640:0",'-frames:v','1','-f','image2pipe','-c:v','png','-'])
    for j,im in enumerate([Image.open(io.BytesIO(raw))]+[Image.open(root/f'{k}-{n}-{i}.ppm') for n in [0,1]]):
        sheet.paste(im.convert('RGB').resize((480,270),Image.Resampling.LANCZOS),(13+j*490,y))
p=Path.home()/'Downloads/InternData-A1-叠衣物左手渲染诊断.jpg';sheet.save(p,quality=94,subsampling=0);print(p)
