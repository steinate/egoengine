from refit_tasks import *
from parts import patch,audit_part,contact_intent
V='overnight_affordance'
class Semantic(Policy):
    def __init__(self,k):
        super().__init__(k);self.key=k
    def anchors(self,j,P,sk,tree,M,mode):
        m=patch(self.key,j)
        if m is None or mode=='push':return super().anchors(j,P,sk,tree,M,mode)
        pts,nrm,mask=super().anchors(j,P,sk,tree,M,mode)
        mask[:]=0
        for i,d in enumerate(m['digits']):
            pts[d]=(m['points'][i]-M[:3,3])@M[:3,:3]*1000;nrm[d]=m['normals'][i]@M[:3,:3];mask[d]=1
        return pts,nrm,mask
def task(k):
    row=specs[k];p=plan[k];s0=p['variant'];base=folder/('candidate' if s0=='after' else s0)/k/'worker.npz' if s0!='before' else Path(row['input']['worker']);z=dict(np.load(base));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform']);ev=read(folder/s0/(k+'.json'));cfg={}
    out=folder/V/k;out.mkdir(exist_ok=True,parents=True)
    if not (out/'config.json').is_file():
        for s in 'LR':cfg[s]=solve_side(k,s,x,z,g,row,ev,Semantic(k))
        np.savez_compressed(out/'worker.npz',**dict(z,local=x))
        (out/'config.json').write_text(json.dumps(dict(key=k,source=row,parent=s0,worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),contact_maps=cfg,event_policy=p['events']),ensure_ascii=False))
    evaluate(k,V);assess((V,k));audit_part((k,V));print(k,check(k,V),flush=True)
if __name__=='__main__':
    for k,r in plan.items():
        if r['freeze'] or not any(contact_intent(k,e.get('object','')) for e in specs[k]['windows']):continue
        try:task(k)
        except Exception:(HERE/(k+'.semantic-error')).write_text(traceback.format_exc())
