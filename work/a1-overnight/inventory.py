"""Bind the media actually shown in both galleries; exclude protected poses by identity."""
import base64
import hashlib
import json
import mmap
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ART = Path.home() / 'Documents/Codex/artifacts'
OUT = ART / 'a1-overnight'
sys.path.insert(0, str(HERE.parent / 'a1-parcel-smooth'))
from publish_basic import pub

def digest(data):
    return hashlib.sha256(data).hexdigest()

def recipe(k, e):
    obj = str(e.get('object', '')).lower()
    if e.get('mode')=='food' or e.get('link')=='food':return '食物外缘两侧对捏，手背避开炉腔边缘'
    if k=='organize_the_colorful_cups':return '杯把中段，拇指与对侧指腹夹持'
    if obj=='tooth_paste':return '软管中段包握，留出管口'
    if k.startswith('stack_the_boxes') and obj=='place_object':return '双手对侧端盘，指腹托住盘边'
    if 'vertex' in e: return '布料边缘双面捏持'
    if k.startswith(('push_the_storage','close_the_microwave','close_the_laptop','close_the_package','close_the_trashcan','close_the_electriccooker')) or e.get('mode')=='push' or k=='open_the_microwave_right_arm_part2': return '指腹或掌面沿运动方向推压'
    if 'hearth' in k: return '拇指与指腹在旋钮两侧施加切向力'
    if 'watering' in k or 'cup_on_rack' in k: return '握把中段，掌外指内'
    if any(t in k for t in ['markpen','flower','brushes']) or obj in ('fork','knife','tooth_brush'): return '细杆三指捏持，拇指对向'
    if 'plate' in obj or 'tray' in k or 'sandwich' in k: return '薄边上下指腹对捏'
    if 'boxes' in k or 'package' in k: return '方形侧面或可托下缘'
    if 'storagefurniture' in k: return '从拉手或折边内侧钩拉'
    if 'glues' in k or 'colorful_cups' in k or obj=='tooth_paste': return '圆柱外壁分散包握'
    if 'microwave' in k and obj=='food': return '食物外缘对捏'
    if any(t in k for t in ('microwave','laptop','trashcan','_pot')): return '沿活动边或凸缘接合'
    return '按实物网格和重心选择相对表面'

def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'manifest.json').exists():raise SystemExit('Frozen source inventory exists; update contact policies separately.')
    full = pub.dl/'InternData-A1-A基础操作-机械臂与人手对照.html'
    share = pub.dl/'InternData-A1-90项操作对照-分享版.html'
    inv = json.loads((ART/'a1-all-grasps/inventory.json').read_text())
    ledger = json.loads((ART/'a1-all-grasps/ledger.json').read_text())
    manifest = {}
    with full.open('rb') as a, share.open('rb') as b, mmap.mmap(a.fileno(),0,access=mmap.ACCESS_READ) as x, mmap.mmap(b.fileno(),0,access=mmap.ACCESS_READ) as y:
        rows = json.loads(x[slice(*pub.tag(x,'data'))])
        for row in rows:
            k=row['key']
            frozen='人工验收' if row.get('humanReview') else ('上一批已修正' if k.startswith('pour_') else '')
            clips={s:digest(base64.b64decode(x[slice(*pub.tag(x,'media-'+k+s))],validate=True)) for s in ['', '-front']}
            clip=base64.b64decode(y[slice(*pub.tag(y,'media-'+k))],validate=True)
            triplet=digest(clip)
            cine=OUT/'review_inputs'/(k+'.mp4')
            if not frozen:
                cine.parent.mkdir(exist_ok=True)
                if not cine.exists() or pub.sha(cine)!=triplet:cine.write_bytes(clip)
            variant=ledger[k]['published_variant']
            folder=ART/'a1-all-grasps/released'/k
            if (folder/'video.json').exists() and json.loads((folder/'video.json').read_text())['sha']==triplet:
                cc=json.loads((folder/'config.json').read_text()); worker=cc['worker_sha256'];variant=cc['published_variant']
            elif k=='push_the_storagefurniture_left_arm_middle':
                cc=json.loads((ART/'a1-drawer-register/config.json').read_text());worker=cc['worker_sha256'];variant='registered_drawer'
                assert pub.sha(ART/'a1-drawer-register/triplet.mp4')==triplet
            elif frozen: worker=row['config']['motion']['sha256']
            else:
                wk=ART/'a1-all-grasps/poses/published'/k/'worker.npz'
                assert wk.exists(),k
                worker=pub.sha(wk)
                assert worker==inv[k]['sha'] and variant=='before',(k,worker,variant)
            manifest[k]=dict(name=row['name'],group=row['cat'],freeze=frozen,worker=worker,variant=variant,original_gallery_worker=row['config']['motion']['sha256'],original_gallery_clips=clips,triplet=triplet,frames=row['frames'],episode=row['episode'],view=row['recorded_view'],events=[dict(window=e,grip=recipe(k,e)) for e in inv[k]['windows']])
    assert len(manifest)==90 and sum(bool(v['freeze']) for v in manifest.values())==8
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    print('Locked 8, queued 82')
if __name__=='__main__':main()
