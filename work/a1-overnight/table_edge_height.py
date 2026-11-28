"""Intersect calibrated planes from a fixed rear tabletop edge seen by all three recorded cameras."""
from source_plane import *
from scipy.optimize import minimize_scalar
# Points on the straight section only, excluding the rounded corners. Coordinates on 400x230 recorded images.
edges={
 'insert_the_markpen_in_penholder_left_arm':[
 [[(44,18),(338,18)],[(73,54),(383,99)],[(47,138),(274,155)]],
 [[(22,75),(378,73)],[(10,99),(385,150)],[(101,194),(270,209)]]],
 'insert_the_flower_in_vase_left_arm':[
 [[(45,19),(345,19)],[(67,54),(385,36)],[(25,54),(282,43)]],
 [[(20,74),(165,74)],[(15,109),(170,101)],[(18,109),(278,93)]]]}
def run(k):
    raw=Path(json.loads((here/'status/raw-support.json').read_text())[k]['raw']);conf=json.loads((raw/'lmdb/info.json').read_text());order=[q.replace('_camera_params','') for q in conf if q.endswith('_camera_params')]
    with lmdb.open(str(raw/'lmdb'),readonly=True,lock=False,readahead=False) as env,env.begin() as tx:
        series=np.asarray(pickle.loads(tx.get(b'camera2env_pose'))).reshape(-1,len(order),4,4);cfg=pickle.loads(tx.get(b'json_data'))
    cams=['head','hand_left','hand_right'];camera={};imgs={}
    for s in cams:
        C=series[0,order.index(s)]@np.diag([1.,-1.,-1.,1.]);K=np.asarray(cfg[s+'_camera_params']);sz=(1280,720) if s=='head' else (640,480);K[0]*=400/sz[0];K[1]*=230/sz[1];camera[s]=C,K;imgs[s]=cv2.imread(str(here/'rgb_support'/(k+'-'+s+'.jpg')),0).astype(float)
    res=[]
    for feature,group in enumerate(edges[k]):
        lines=[]
        for s,pair in zip(cams,group):
            uv=np.linspace(*np.asarray(pair,float),30);image=imgs[s];actual=[]
            for x,y in uv:
                ix=int(x);iy=int(round(y));ys=np.arange(iy-3,iy+4);dy=np.abs(image[ys+1,ix]-image[ys-1,ix])
                if dy.max()>=4:actual.append([x,ys[np.argmax(dy)]])
            if len(actual)>=15:
                slope,off=np.polyfit(np.array(actual)[:,0],np.array(actual)[:,1],1);uv[:,1]=slope*uv[:,0]+off
            line=np.cross([*uv[0],1],[*uv[-1],1]);line=line/np.linalg.norm(line[:2]);lines.append((line,uv))
        for j in (1,2):
            C,K=camera['head'];W,V=camera[cams[j]];uv=lines[0][1];ray=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T@C[:3,:3].T
            def loss(h):
                xyz=C[:3,3]+ray*((h-C[2,3])/ray[:,2])[:,None];local=(xyz-W[:3,3])@W[:3,:3];px=local@V.T;px/=px[:,2:];return np.sqrt(np.mean((px@lines[j][0])**2))
            fit=minimize_scalar(loss,bounds=(.85,1.3),method='bounded');res.append(dict(feature=feature,pair='head-'+cams[j],height=fit.x,rms_px=fit.fun,error_if_height_plus5mm_px=loss(fit.x+.005),annotations=group))
    (here/'rgb_support'/(k+'-edge.json')).write_text(json.dumps(res));print(k,[(x['pair'],x['feature'],round(x['height'],4),round(x['rms_px'],2)) for x in res],flush=True)
if __name__=='__main__':
    for k in edges:run(k)
