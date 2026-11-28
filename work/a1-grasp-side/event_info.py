from targets import *
def info(k,n,s,v):
 m,d,h,g,e,b,end,tri,T,c,u=frames(k,n,s);dr=out/v/'final'/k;d=np.load(dr/'worker.npz');G=h.fk(d['local'],d['world_transform']);ct=int(e.get('gripper_close',b));obj=T@np.linalg.inv(T[b]);centre=obj[ct,:3,:3]@c+obj[ct,:3,3];ret=dict(event_begin=b,gripper_close=e.get('gripper_close'),motion_onset=e.get('motion_onset'))
 for label,gg in [('before',g),('after',G)]:
    w,p=pose(h,gg,s);own=normal(h,gg)[ct]*(1 if s=='R' else -1);ret[label]=dict(palm_mm=float((p[ct]-centre)@own*1000),wrist_mm=float((w[ct]-centre)@own*1000))
 print(k,ret)
if __name__=='__main__':info(*sys.argv[2:6])
