from pathlib import Path
from PIL import Image, ImageDraw
import io,subprocess
c=Path.home()/'Documents/Codex/artifacts/a1-conveyor-grip'
for key,frames in [('pick_ham_sandwich_on_conveyor',[438,485,750,775]),('pick_the_package_on_conveyor',[350,370,403,455])]:
    sheet=Image.new('RGB',(1000,158*len(frames)),'white')
    for j,frame in enumerate(frames):
        for i,view in enumerate(['tasks','front']):
            video=c/('aligned' if 'package' in key else 'final')/key/view/'pair.mp4'
            if not video.is_file():continue
            blob=subprocess.check_output(['ffmpeg','-loglevel','error','-ss',str(frame/30),'-i',str(video),'-vf','crop=640:360:640:0,scale=500:281','-frames:v','1','-c:v','png','-f','image2pipe','-'])
            # Show the full camera image, downscaled to fit the contact sheet.
            im=Image.open(io.BytesIO(blob)).resize((280,158));sheet.paste(im,(i*280,j*158));ImageDraw.Draw(sheet).text((i*280+5,j*158+4),str(frame),fill='black',stroke_fill='white',stroke_width=1)
    sheet.crop((0,0,560,sheet.height)).save(c/(key+'-final.jpg'))
