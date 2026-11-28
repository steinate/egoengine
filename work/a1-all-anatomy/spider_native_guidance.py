"""Optional native-skin contact guidance around the unchanged SPIDER sampler.

This is our reward adapter, NOT the upstream reward. It adds actual surface
contact, normal opposition and distal self-clearance to upstream tracking.
Object state remains completely passive. Full native-mesh acceptance is still
required because these sparse pad tests are not whole-hand collision tests.
"""
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
import torch


class NativeContactGuidance:
    def __init__(self, path):
        self.z=dict(np.load(path))
        self.points=self.z['coeff']
        self.body=self.z['body_ids']
        self.pads=[self.z['pad_'+str(i)] for i in range(5)]

    def signed(self, points):
        z=self.z;shape=points.shape[:-1]
        coordinates=(points.reshape(-1,3)-z['sdf_lo'])*z['sdf_scale']
        clipped=np.clip(coordinates,0,np.array(z['sdf'].shape)-1)
        value=map_coordinates(z['sdf'],clipped.T,order=1,mode='nearest')
        value+=np.linalg.norm((coordinates-clipped)/z['sdf_scale'],axis=1)
        return value.reshape(shape)

    def cost(self, env):
        q=env.xquat[:,self.body]
        matrices=Rotation.from_quat(q[...,[1,2,3,0]].reshape(-1,4)).as_matrix().reshape(*q.shape[:-1],3,3)
        transforms=np.concatenate([matrices,env.xpos[:,self.body,:,None]],axis=-1)
        vertices=np.einsum('vbk,nbik->nvi',self.points,transforms,optimize=True)
        obj=int(self.z['object_body'])
        rotation=Rotation.from_quat(env.xquat[:,obj][:,[1,2,3,0]]).as_matrix()
        local=np.einsum('nvi,nij->nvj',vertices-env.xpos[:,obj,None],rotation)
        sd=self.signed(local)
        normals=[];missing=np.zeros(len(local))
        for pad in self.pads[:2]:
            near=np.argsort(abs(sd[:,pad]),axis=1)[:,:5]
            nearest=np.asarray(pad)[near]
            selected=local[np.arange(len(local))[:,None],nearest]
            distances=sd[np.arange(len(local))[:,None],nearest]
            missing+=np.maximum(abs(distances).mean(1)-.0005,0)
            gradient=np.stack([(self.signed(selected+.0004*a)-self.signed(selected-.0004*a))/.0008 for a in np.eye(3)],-1)
            gradient/=np.maximum(np.linalg.norm(gradient,axis=-1,keepdims=True),1e-9)
            normal=gradient.mean(1);normal/=np.maximum(np.linalg.norm(normal,axis=-1,keepdims=True),1e-9)
            normals.append(normal)
        dot=(normals[0]*normals[1]).sum(1)
        phase=np.clip((self.z['source_frames'][env.frame]-float(self.z['contact_start'])+8)/8,0,1)
        penetration=np.maximum(-sd.min(1)-.001,0)
        self_depth=np.zeros(len(local))
        for i,a in enumerate(self.pads):
            for b in self.pads[i+1:]:
                distance=np.linalg.norm(vertices[:,a,None]-vertices[:,None,b],axis=-1).min((1,2))
                self_depth=np.maximum(self_depth,np.maximum(.0007-distance,0))
        # Shared long-finger flexion increments are preferred, but geometry can
        # justify small deviations. Angles are the same native joint mapping.
        flex=env.qpos[:,self.z['long_flex_q']]
        incoherent=np.maximum(np.ptp(flex,axis=1)-np.deg2rad(12),0).mean(1)
        value=phase*(20*missing+.04*np.maximum(dot+.6,0))+30*penetration+60*self_depth+.08*incoherent
        # XYZ joint boxes do not constrain the composed CMC rotation cone.
        # Penalize the actual composed angle; final native validation remains
        # mandatory, since this reward is not a hard mechanical constraint.
        cmc_excess=np.zeros(len(local))
        if 'thumb_cmc_q' in self.z:
            cmc=Rotation.from_euler('XYZ',env.qpos[:,self.z['thumb_cmc_q']]).magnitude()
            cmc_excess=np.maximum(cmc-float(self.z['thumb_cmc_limit_rad']),0)
            value+=cmc_excess*.5+cmc_excess**2*2
        return value,dict(native_missing_contact_m=missing,native_normal_dot=dot,
                          native_pad_depth_m=penetration,native_pad_self_depth_m=self_depth,
                          native_thumb_cmc_excess_rad=cmc_excess)


def install(cpu):
    original=cpu.get_reward
    cache={}
    def reward(config,env,ref=None):
        value,info=original(config,env,ref)
        path=Path(config.model_path).with_name('native-contact.npz')
        if path not in cache:cache[path]=NativeContactGuidance(path)
        cost,extra=cache[path].cost(env)
        info.update({key:torch.from_numpy(np.asarray(v).copy()).float() for key,v in extra.items()})
        return value-torch.from_numpy(cost.copy()).float(),info
    cpu.get_reward=reward


def install_long_finger_synergy(cpu):
    """Couple the sampled long-finger flexion increments, not their geometry.

    This is our explicit action adapter. The unchanged upstream sampler still
    evaluates physics; thumb opposition and wrist controls remain independent.
    """
    original=cpu._command
    mapping={}
    def command(env,ctrl):
        key=id(env)
        if key not in mapping:
            names=[env.mj_model.joint(j).name for j in range(env.mj_model.njnt)]
            groups=[];inactive=[]
            active=set(env.scene.get('native_active_digits',np.arange(5)).tolist())
            finger_dofs=env.scene['finger_dof'][0].tolist()
            for segment in range(3):
                indices=[]
                for digit_number,digit in enumerate(['Index','Mid','Ring','Pinky'],1):
                    suffix=f'_{digit}{segment+1}_'+('1' if segment==0 else '0')
                    joint=next(env.mj_model.joint(name) for name in names if name.endswith(suffix))
                    address=6+finger_dofs.index(int(joint.dofadr[0]))
                    if digit_number in active:indices.append(address)
                    else:inactive.append(address)
                if indices:groups.append(indices)
            # MCP spread noise is not needed to load the precision pinch.
            if 'native_active_digits' in env.scene:
                for digit in ['Index','Mid','Ring','Pinky']:
                    joint=next(env.mj_model.joint(name) for name in names if name.endswith('_'+digit+'1_0'))
                    inactive.append(6+finger_dofs.index(int(joint.dofadr[0])))
            mapping[key]=(groups,inactive)
        adapted=np.asarray(ctrl).copy()
        groups,inactive=mapping[key]
        for indices in groups:adapted[:,indices]=adapted[:,indices].mean(1,keepdims=True)
        if inactive:adapted[:,inactive]=0
        original(env,adapted)
    cpu._command=command

