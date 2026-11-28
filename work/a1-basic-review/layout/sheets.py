from pathlib import Path
import json,tempfile,subprocess,io
from PIL import Image,ImageDraw
b=Path(tempfile.gettempdir())/'a1-basic-review'
rows=json.loads((b/'rows.json').read_text());directory=b/'layout-aligned'
for k in range(0,len(rows),8):
    sheet=Image.new('RGB',(960,((min(8,len(rows)-k)+1)//2)*166),'#fafafa');d=ImageDraw.Draw(sheet)
    for i,row in enumerate(rows[k:k+8]):
        src=directory/row['key']/'pair.mp4'
        if not src.exists():continue
        audit=json.loads((directory/row['key']/'evidence.json').read_text()) if (directory/row['key']/'evidence.json').exists() else None
        if not audit:continue
        info=audit['stance']
        data=subprocess.check_output(['ffmpeg','-v','error','-ss',str((row['frames']//2)/row['fps']),'-i',src,'-frames:v','1','-vf','scale=480:135','-c:v','mjpeg','-f','image2pipe','pipe:1'])
        img=Image.open(io.BytesIO(data))
        x=i%2*480;y=i//2*166
        sheet.paste(img,(x,y+24));d.text((x+4,y+4),row['key'],fill='#1a2328')
    sheet.save(directory/('sheet-'+str(k)+'.jpg'),quality=92)
