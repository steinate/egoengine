"""Check the published pixels, independent native USD fingers, and the recorded target identity."""
from pathlib import Path
import json, subprocess
import numpy as np

def check(folder, profiles, movie):
    key="pick_object_right";other=key+"2"
    native=np.load(folder/"native.npz")
    identity=np.load(folder/"identity.npz")
    before=np.load(folder/"before.npz")
    model=np.load(profiles/(key+".npz"))
    C=model["T"][:,:3,:3]@model["center"]+model["T"][:,:3,3]
    motion=int(np.flatnonzero(np.linalg.norm(np.diff(C,axis=0),axis=1)>.002)[0]+1)
    rising=int(np.flatnonzero(C[:,2]>C[0,2]+.005)[0])
    frames=native["frames"]; hold=(frames>=100)&(frames<316)
    assert list(frames[hold])==list(range(100,316))
    gaps=native[key]; target=(gaps[:,0]<3.5)&((gaps[:,1:]<3.5).sum(1)>=2)
    other_min=float(native[other][hold].min())
    assert target[hold].all() and other_min>12 and target[frames==motion-1].all() and target[frames==rising].all()
    before_r,after_r=before["R_"+key],identity["R_"+key]
    after_b=identity["R_"+other]
    assert after_r[0,1]>25 and after_b[0,1]>20
    assert after_b[:316,2:].min()>10 and after_b[325:370,0].max()<.1
    near=after_b[393:398,2:].min(1)
    assert near.max()<3.5 and after_b[316:456,0].max()<3
    # The projected moving CAD must coincide with visible red metal at original resolution.
    # During pickup both objects are distinguishable. Test a continuous sequence up to the image boundary.
    end=175
    cmd=["ffmpeg","-v","error","-i",str(movie),"-vf","crop=640:360:640:0","-frames:v",str(end),
         "-f","rawvideo","-pix_fmt","rgb24","pipe:1"]
    rgb=np.frombuffer(subprocess.check_output(cmd),dtype=np.uint8).reshape(end,360,640,3)
    hits=[];dist=[]
    for f in range(98,end):
        j=np.where(frames==f)[0][0]
        l,t,r,b=np.rint(native[key+"_box"][j]).astype(int)
        l=max(l,0);t=max(t,0);r=min(639,r);b=min(359,b)
        a=rgb[f,t:b+1,l:r+1].astype(float)
        red=(a[:,:,0]>60)&(a[:,:,0]>1.6*a[:,:,1])&(a[:,:,0]>1.45*a[:,:,2])
        y,x=np.where(red)
        hits.append(len(x))
        if len(x):
            uv=np.column_stack([x+l,y+t])
            fingers=native[key+"_uv"][j]
            dist.append(float(np.linalg.norm(uv[:,None]-fingers,axis=-1).min()))
    assert min(hits)>12 and max(dist)<12,(min(hits),max(dist))
    return dict(moving_prim="/World/pick_object_right/Aligned",asset=str(model["asset"]),neighbor_prim="/World/pick_object_right2/Aligned",
                first_displacement_frame=motion,first_lift_5mm_frame=rising,frame_index_base=0,
                commanded_support_frames=int(hold.sum()),native_thumb_and_two_fingers_within_3p5mm=int(target[hold].sum()),
                max_native_thumb_gap_mm=float(gaps[hold,0].max()),max_second_opposing_digit_gap_mm=float(np.sort(gaps[hold,1:])[:,1].max()),
                minimum_native_distal_skin_to_neighbor_mm=other_min,
                opening_can_depth_before_mm=float(before_r[0,0]),opening_can_clearance_after_mm=float(after_r[0,1]),
                early_bottle_penetration_before_mm=float(before["R_"+other][316:456,0].max()),early_bottle_penetration_after_mm=float(after_b[316:456,0].max()),
                incidental_push_frames=[393,397],max_finger_gap_during_push_mm=float(near.max()),
                rgb_first_last_frames=[98,end-1],min_red_pixels_in_projected_can=int(min(hits)),max_projected_pad_to_visible_red_px=max(dist))
