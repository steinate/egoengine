"""Keep grasp-selection provenance and geometry beside the exact episode replay."""
from cube_release import *
def archive(k):
 c=Stack(k,'L');o=c.out;pkg=o/'cube-contact';choices=read(pkg/'selection.json');manifest={}
 for s in 'LR':
    c=Stack(k,s);chain=[];ch=choices[s];sub=pkg/('provenance-'+s);sub.mkdir(exist_ok=True)
    # Save every predecessor used by successive sampling or temporal optimization.
    while ch:
        src=o/ch;level=len(chain);item=dict(path=ch)
        if (src/'metrics.json').exists():
            m=read(src/'metrics.json');item['parameters']=m
            ch=m.get('input')
        elif (src/'rollout.json').exists():
            r=read(src/'rollout.json');item['seed']=r['seed'];fn=f'{level}-rollout.json';shutil.copy2(src/'rollout.json',sub/fn)
            item['candidate_results']=fn;item['selected']=read(src/'choice.json')
            ch=r['source'] if '/' in r['source'] else 'screen/'+r['source']
        else:raise ValueError(src)
        chain.append(item)
    probe=dict(np.load(c.probe));mesh={n:v for n,v in probe.items() if n.startswith('obj_')}
    np.savez_compressed(sub/'collision-object.npz',**mesh,world_from_object=c.O)
    manifest[s]=dict(object=c.ev['object'],event=c.j,trajectory_frames=c.row['frames'],source_sha256=digest(c.probe),selection=chain,solver='SPIDER sampling optimizer 1d607af226dcb5aeb8c1013335732ab513fff125; native surface-patch residuals inspired by ContactOpt',touch_test_mm=2.5)
 (pkg/'recipe.json').write_text(json.dumps(manifest))
 # Interim files in this staging directory must not be confused with a final selection.
 for s in 'LR':
    for fn in ['choice.json','rollout.json','metrics.json']:
        p=pkg/(s+'-'+fn)
        if p.is_file() and not (o/choices[s]/fn).is_file():p.unlink()
if __name__=='__main__':archive(sys.argv[1])
