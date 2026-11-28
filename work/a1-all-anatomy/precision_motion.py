"""Retarget a geometry-relative pinch across the full observed event, and retain all rejection reasons."""
from precision_contact import *
from cube_arm import solve_arm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from rotation_path import sequence_slerp
class PinchMotion(Precision):
    interpolate_rotation=staticmethod(sequence_slerp)
    parameter_smoothing=15.
    direct_arm_solution=True
    def __init__(self,*args):
        super().__init__(*args)
        original=fk(self.z['local'],parents,self.z['world_transform'])
        self.stance_reference=np.median(original[self.a:self.b,jids(self.s)[0],:3,3],axis=0)
        self.lateral_axis=unit(np.median(original[:,jids('R')[0],:3,3]-original[:,jids('L')[0],:3,3],axis=0))
    def seed_pose(self,grip):
        if 'stance_reference' not in grip:return self.z['local'].astype(float).copy()
        x=np.repeat(self.z['local'][:1].astype(float),len(self.z['local']),axis=0)
        # Select body placement once, before the episode. Do not animate the body
        # to a different height during acquisition merely to compensate reach.
        u,e,w=jids(self.s);G=fk(x[:1],parents,self.z['world_transform'])[0]
        shift=grip['stance_reference']-G[u,:3,3]
        x[:,0,:3,3]+=shift@self.z['world_transform'][:3,:3]
        def frame(a,b):
            a=unit(a);b=unit(b-a*(a@b));return np.stack([a,b,np.cross(a,b)],axis=1)
        forward=unit(np.cross([0,0,1],self.lateral_axis))
        for side in 'LR':
            u,e,w=jids(side);sign=1 if side=='R' else -1
            el=rest[e,:3,:3]@axisrot([1,0,0],np.deg2rad(35.))
            U=frame(.45*sign*self.lateral_axis-.15*forward+[0,0,-1.],
                    .15*sign*self.lateral_axis+forward)@frame(rest[e,:3,3],el@rest[w,:3,3]).T
            x[:,u,:3,:3]=G[parents[u],:3,:3].T@U
            x[:,e,:3,:3]=el;x[:,w,:3,:3]=rest[w,:3,:3]
        return x
    def approach_path(self,x,g,grip):
        f=np.arange(len(x));end=self.b;lead=min(190,max(65,self.a-5));blend=ease((f-self.a+lead)/(lead-17));closed=ease((f-self.a+23)/21)*ease((end+14-f)/15)
        # Preserve the new, geometry-relative wrist frame through release. Returning
        # to the source wrist frame during a short episode tail caused elbow snaps.
        O=self.O[f.clip(0,end-1)];target=O@grip['M'];pos=target[:,:3,3].copy()
        # Explicitly retain the fitted four-finger synergy as the hand closes.
        sh=grip['shape'];pre=sh.copy();sign=1 if self.s=='R' else -1
        pre[1:]=sh[1:]@axisrot([0,0,sign],np.deg2rad(-np.minimum(grip['parameters'][15:27].reshape(4,3),[6,10,8])))
        orientation=target[:,:3,:3]
        if 'open_shape' in grip:
            if len(grip['open_cross_frames']):raise ValueError('Pregrasp closure intersects native fingers')
            pre=grip['open_shape'];opened=O@grip['open_M']
            pos=opened[:,:3,3]+(pos-opened[:,:3,3])*closed[:,None]
            orientation=qslerp(opened[:,:3,:3],orientation,closed[:,None])
        pos[:,2]+=.065*(1-ease((f-self.a+60)/30))+.05*ease((f-end-6)/26)
        near=qslerp(np.broadcast_to(pre,(len(f),*pre.shape)),sh,closed[:,None,None,None])
        return g[:,self.w,:3,3]+(pos-g[:,self.w,:3,3])*blend[:,None],sequence_slerp(g[:,self.w,:3,:3],orientation,blend[:,None]),blend,qslerp(x[:,self.ids,:3,:3],near,blend[:,None,None,None])
def run(k):
    c=PinchMotion(k,0);out=dest/'affordance-review'/k;source=c.z['local'];orig=fk(source,parents,c.z['world_transform']);reports=[]
    for path in sorted(out.glob(os.getenv('PRECISION_SEED_PATTERN','event-0-pinch-*.npz'))):
        if '-motion' in path.stem or '-load' in path.stem:continue
        grip=dict(np.load(path))
        if grip['cross'] or grip['depth']>4:continue
        x=solve_arm(c,c.seed_pose(grip),grip).astype(source.dtype);g=fk(x,parents,c.z['world_transform']);q,bad=limits(x,g,c.s);cross=hits_all(g,c.sk);ii=np.arange(c.a,c.b);d=c.field.query(whole_skin(g[ii],c.sk),ii)*1000
        contact=(abs(d[:,c.pads[0]]).min(1)<3)&(abs(d[:,c.pads[1]]).min(1)<3);B=angles(x,rest,names,c.s);coherence=np.max(np.ptp(B[ii],axis=1),axis=0)
        width=np.linalg.norm(g[:,jids('R')[0],:3,3]-g[:,jids('L')[0],:3,3],axis=1);m=motion(g,x)[c.s]
        r=dict(seed=path.name,source_sha256=hashlib.sha256((c.p/'worker.npz').read_bytes()).hexdigest(),bad=int(bad.sum()),cross_frames=np.flatnonzero(cross).tolist(),contact_fraction=float(contact.mean()),hand_depth_max_mm=float(-d.min()),finger_flexion_spread_deg=coherence.tolist(),shoulder_span_m=[float(width.min()),float(width.max())],elbow=q['肘横移'],motion=m,peak_joint_step_deg=max(peakrot(x[:,j,:3,:3]) for j in [*jids(c.s),*c.ids.ravel()]))
        r['passed_geometry']=bool(not r['bad'] and not r['cross_frames'] and r['contact_fraction']>.95 and r['hand_depth_max_mm']<4 and r['elbow']['max']<=8 and r['peak_joint_step_deg']<6 and m['wrist_accel_peak_mm_frame2']<14 and width.min()>.29)
        r['status']='awaiting_visual_and_free_object_test' if r['passed_geometry'] else 'rejected_before_render';name=path.stem+'-motion';np.savez_compressed(out/(name+'.npz'),**dict(c.z,local=x));(out/(name+'.json')).write_text(json.dumps(r));reports.append(r);print(k,path.stem,r['status'],round(r['hand_depth_max_mm'],1),round(r['contact_fraction'],2),r['bad'],len(r['cross_frames']),flush=True)
    (out/'candidates.json').write_text(json.dumps(reports))
if __name__=='__main__':run(sys.argv[1])
