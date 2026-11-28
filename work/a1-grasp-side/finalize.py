"""Register completed camera-matched releases in the same directory as their side audit."""
import hashlib,json,sys
from pathlib import Path
def read(p):return json.loads(p.read_text())
def finish(root,specs):
    screen=read(root/'screen.json');camera=root.parent/'a1-recorded-camera';updates={}
    for spec in specs:
        version,key=spec.split('/');base=root/version;motion=base/'final'/key;qa=read(motion/'verify.json');release=read(motion/'publication.json')['release']
        assert release['publish'] and not qa['reasons']
        assert hashlib.sha256((motion/'worker.npz').read_bytes()).hexdigest()==release['worker']==qa['worker']
        views={}
        for v in qa['grasp_site_change']['pad_in_frame']:
            folder=base/'review'/v/key;movie=read(folder/'render.json');old=read(camera/v/key/'render.json')
            assert movie['frames']==qa['frames']==old['frames'] and movie['inputs'][1:]==old['inputs'][1:] and movie['inputs'][0]==qa['worker']
            assert movie['output_sha256']==hashlib.sha256((folder/'pair.mp4').read_bytes()).hexdigest() and movie['max_camera_matrix_error']<1e-7 and movie['max_pts_error_s']<.001
            views[v]=str((folder/'pair.mp4').relative_to(root))
        updates[key]=dict(trajectory=str((motion/'worker.npz').relative_to(root)),views=views,worker=qa['worker'],audit=str((motion/'verify.json').relative_to(root)))
    index=dict(screened_tasks=len(screen),interaction_windows=sum(map(len,screen.values())),changes=updates)
    tmp=root/'latest.tmp';tmp.write_text(json.dumps(index,ensure_ascii=False,indent=2));tmp.replace(root/'latest.json');print(len(updates),'validated and registered')
if __name__=='__main__':finish(Path(sys.argv[1]),sys.argv[2:])
