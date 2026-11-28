"""Keep failed attempts separate from published IK, including their exact worker, source and frame measurements."""
from pathlib import Path
import io,json,subprocess,tarfile,tempfile,sys
from stage import ssh
here=Path(__file__).resolve().parent;cache=Path.home()/'Documents/Codex/artifacts/a1-contact-refit-review'
latest={'pick_the_priced_item':69,'sort_the_table_waste':69,'flip_the_package_on_conveyor':94,'close_the_trashcan':94,'close_the_electriccooker':69,'open_the_laptop':69,'push_the_storagefurniture_left_arm_middle':69,'organize_the_teaboxes_language':84,'open_the_microwave_left_arm_part1':93,'close_the_microwave_right_arm':80}
remote="""from pathlib import Path
import tarfile,sys,json
root=Path('/dev/shm/a1-eleven-stage/run');latest=%r
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz') as t:
 for k,v in latest.items():
    for stage in sorted(root.glob('a1-contact-refit-v*')):
        if not stage.name.rsplit('v',1)[-1].isdigit():continue
        num=int(stage.name.rsplit('v',1)[1]);sc=stage/'scores'/(k+'.json')
        if num<69 or not sc.is_file():continue
        files=[sc,*stage.glob(k+'.*.json')]
        if num==v:
            files.extend(p for p in (stage/'smooth'/k).rglob('*') if p.is_file() and p.suffix in ('.npz','.json'))
            files.extend(stage.glob('*.py'));files.extend([stage/'keys.json',stage/'options.json',stage/'offline.sh'])
        if num in (80,93,104,105,106):files.extend(stage.glob('*witness.py'))
        for p in files:
            if p.is_file():t.add(p,arcname=str(Path(k)/p.relative_to(root)))
 for p in (root/'a1-contact-refit-v80').glob('*visibility.py'):t.add(p,arcname='visibility/'+p.name)
"""%latest
dest=cache/'eleven'/'individual-review';dest.mkdir(parents=True,exist_ok=True)
with tempfile.TemporaryFile() as f:
    subprocess.run(ssh+['python3 -'],input=remote.encode(),stdout=f,check=True);f.seek(0)
    with tarfile.open(fileobj=f) as t:t.extractall(dest,filter='data')
print(dest, len(list(dest.glob('*/a1-contact-refit-v*/scores/*.json'))),'trial scores')
