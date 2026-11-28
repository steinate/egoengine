"""Publish only explicitly reviewed, hash-matched triplets. Keep all previous choices pinned."""
import inspect,shutil,zipfile,os,json,sys
from pathlib import Path
from review import *
import publish
from manifest import ledger,section
notes=read(here/'visual.json')
candidates=read(store/'checked.json')
pinned=read(store/'prior-selected.json')
def pick(row):
    k=row['key'];b=pinned[k];approved=notes.get(k)
    d=cache/(approved['version'] if approved else b['version'])
    if d.name=='baseline':return None,[]
    folder=d/'review'/k;screen=read(folder/'checked.json');cfg=read(folder/'config.json');s=read(d/'scores'/(k+'.json'))
    if approved:
        verified=next(z for z in candidates[k]['candidates'] if z['version']==d.name)
        assert approved['sha256']==screen['hash']==verified['video_sha256'] and not screen['rejections'] and not s['rejections'] and verified['status']=='通过'
        assert all(s['after'][key]==0 for key in ('穿目标表面','穿桌面','穿机身','物体先动','运动中脱离'))
        qa.root=d;report=qa.build(dict(row,config=cfg),prior[k]['id'],str(approved['frame'])+' '+approved['note'],{k:{'sha256':screen['hash']}},folder/'triplet.mp4')
        report=verify_current_pixels(verify_early_door(report,d.name),d.name)
        if 'visual_reinspection' in report:cfg['refit']['dual_view_inspection']=report['visual_reinspection']
        if 'independent_onset' in report:cfg['refit']['onset_proof']=report['independent_onset']
        assert report['status']=='通过'
        cfg['refit']['inspection']={'previous_published_version':b['version'],'previous_worker_sha256':prior[k]['worker_sha256'],'previous_video_sha256':prior[k]['video_sha256'],'previous_contact_metrics':candidates[k]['before'],'witness_frame':approved['frame'],'observation':approved['note'],'video_sha256':screen['hash']}
        snap=cache/'surface-release/source'/d.name
        assert (snap/'fit_surface.py').is_file()
        patch_file=snap/(k+'.patches.json')
        if patch_file.exists():
            proof=read(patch_file)
            assert proof['worker_sha256']==cfg['motion']['sha256']
            checked=[]
            for event in proof['events']:
                frames=event['frames']
                assert [f['frame'] for f in frames]==list(range(event['begin'],event['end']))
                assert all(f['opposition'] for f in frames)
                checked.append({'side':event['side'],'start':event['begin'],'end_exclusive':event['end'],'passed_frames':len(frames)})
            cfg['refit']['opposed_digit_surfaces']={'witness_sha256':sha(patch_file),'events':checked}
        if k=='heat_the_food_in_the_microwave':
            proof={n:read(snap/(n+'.json')) for n in ('sleeve-oven','forearm-skin-oven','whole-episode','contact-sight')}
            assert all(not v['crossings'] and v['peak_qualified_edges']==0 for n in ('sleeve-oven','forearm-skin-oven') for v in proof[n].values())
            assert all(not (v['target_ranges'] or v['housing_ranges'] or v['shallow_crossings']) for v in proof['whole-episode'].values())
            cfg['refit']['insertion_verification']=proof
        cfg['refit']['implementation']={p.name:sha(p) for p in sorted(snap.glob('*.py'))}
    else:report=prior[k]
    return ((1,),d,report,cfg,s,screen),[s]
def main():
    results=ledger(candidates,notes)
    publish.candidates=pick
    make=publish.viewer.make_viewer
    def viewer(entries,releases,media,original,output):
        from copy import deepcopy
        entries=deepcopy(entries);temp=store/'previous';(temp/'videos').mkdir(parents=True,exist_ok=True)
        for row in entries:
            k=row['key'];choice=pinned[k]['version']
            options=choice!='baseline' and k in notes
            bp=(cache/choice/'review'/k/'triplet.mp4') if options else (original/'videos'/(k+'.mp4'))
            link=temp/'videos'/(k+'.mp4')
            if link.is_symlink() and link.resolve()!=bp:link.unlink()
            if not link.exists():link.symlink_to(bp)
            if k in candidates:
                if k in notes:
                    releases[k]['surfaceAccepted']=True
                    releases[k]['surfaceReview']='本次穿模复验通过。'+notes[k]['note']
                else:
                    releases[k]['surfaceReview']='本次候选仍有以下问题：'+'、'.join(results[k]['remaining'])+'。当前播放此前发布的版本。'
            if k in notes:
                if options:row['config']=read(cache/choice/'review'/k/'config.json')
                s=dict(releases[k]['score']);s['before']=candidates[k]['before'];before=next(r['dynamics'][1] for r in read(store/'prior-metrics.json') if r['key']==k);s['smoothness']=[before,s['smoothness'][1]]
                releases[k]['score']=s
        make(entries,releases,media,temp,output)
    publish.viewer.make_viewer=viewer
    install='--install' in sys.argv;publish.publish(install)
    pages=publish.dest if install else publish.stage
    audit_file=pages/'InternData-A1-90项三视角质检.html'
    audit_html=audit_file.read_text().replace('90 项均复算；','全库 90 项，本次重算其中 31 项。累计有 ').replace('<section class="filters"',section(results)+'<section class="filters"',1)
    publish.snapshot(audit_file,audit_html)
    manifest=pages/'InternData-A1-31项穿模复验.json'
    manifest.write_text(json.dumps(results,ensure_ascii=False,indent=1))
    kit=pages/'InternData-A1-接触修复复现包.zip';out=kit.with_suffix('.verified.zip')
    shutil.copyfile(kit,out)
    with zipfile.ZipFile(out,'a',zipfile.ZIP_DEFLATED) as z:
        evidence=store/'current-visual-evidence.json'
        if evidence.exists():z.write(evidence,'surface-review/current-visual-evidence.json')
        z.write(here/'visual.json','surface-review/visual.json');z.write(store/'checked.json','surface-review/results.json');z.write(here/'keys.json','surface-review/tasks.json')
        z.write(manifest,'surface-review/ledger.json');z.write(here/'holds.json','surface-review/holds.json')
        for f in sorted(here.glob('*.py')):z.write(f,'surface-review/review-tools/'+f.name)
        for d in sorted(p.name for p in (store/'source').iterdir() if p.is_dir()):
            snap=store/'source'/d
            if d in {n['version'] for n in notes.values()}:assert (snap/'fit_surface.py').exists()
            for f in snap.iterdir():
                if f.is_file() and f.stat().st_size:z.write(f,'surface-review/solver/'+d+'/'+f.name)
        if (store/'food-visibility.json').exists():z.write(store/'food-visibility.json','surface-review/microwave-food-projection.json')
    os.replace(out,kit)
if __name__=='__main__':main()
