"""Select a bilateral tray grip that keeps contact under small changes to pad placement."""
from tray_balance_search import *
if __name__=='__main__':
    prev=json.loads((PATH/'1/balance-search.json').read_text());base=np.array(prev['tested'][0]['material_mm']).ravel()
    draws=qmc.Sobol(6,scramble=True,seed=383).random_base2(8);p=np.r_[base[None],base+(draws*2-1)*1.7]
    def rank(r):
        costs=[]
        for t in r['trials'].values():
            for b in t['blocks'].values():
                costs.extend([max(0,1-b['support_fraction'])*40,b['max_rotation_error_deg']/19,b['max_position_error_mm']/24])
            costs.extend([t['tray']['peak_normal_per_contact_N']/77,t['tray']['max_carry_error_mm']/23])
        return max(costs)+.13*sum(costs)/len(costs)
    with ProcessPoolExecutor(4) as pool:
        one=sorted(pool.map(case,[(h,[.45]) for h in p],chunksize=2),key=rank)
        two=sorted(pool.map(case,[(r['material_mm'],[.45,.65]) for r in one[:48]]),key=rank)
        jitter=(qmc.Sobol(6,scramble=True,seed=38).random_base2(2)-.5)*.2
        hist=[]
        for item in two[:9]:
            variants=list(pool.map(case,[(np.asarray(item['material_mm']).ravel()+d,[.45,.65]) for d in jitter]))
            hist.append((max(rank(j) for j in variants+[item]),item,variants))
        score,best,checks=min(hist,key=lambda t:t[0])
    guide=dict(parent_worker=prev['parent_worker'],tested=[best],perturbed=checks,score=score,screened=len(p))
    (PATH/'1/robust-search.json').write_text(json.dumps(guide));print(score,best,flush=True)
