from source_plane import *
def explore(k):
 p=Path(json.loads((here/'status/raw-support.json').read_text())[k]['raw'])
 with lmdb.open(str(p/'lmdb'),readonly=True,lock=False,readahead=False) as env,env.begin() as tx:
    for key in ('json_data','meta_info'):
        blob=tx.get(key.encode())
        if blob:
            obj=pickle.loads(blob);print(key,list(obj)[:70] if isinstance(obj,dict) else str(type(obj)))
 pp=p/'meta_info.pkl'
 if pp.exists():
    a=pickle.loads(pp.read_bytes());print(type(a))
    if isinstance(a,dict):
        for k,v in a.items():print(k,str(v)[:135])
if __name__=='__main__':explore('insert_the_flower_in_vase_left_arm')
