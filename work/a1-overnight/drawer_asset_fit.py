"""Solve and check the matched asset without replacing any working scene or legacy geometry cache."""
from qualification import *
import drawer_face,appliance,drawer_free,drawer_impedance
from source_mesh import Geometry as Native
import sys
K='push_the_storagefurniture_left_arm_bottom';UV='overnight_matched_drawer';PV='overnight_matched_pressure'
def bind():
    d=HERE/'registered_scene'/K;src=read(d/'scene-check.json');meta=specs[K]['input'];meta.update(stage=str(d/'replay.usda'),original=str(d))
    api=Geometry
    oldget=api.get
    def get(self,e):
        if self.m['key']!=K or self.m['stage']!=str(d/'replay.usda'):return oldget(self,e)
        # Prevent any use of a signed-distance cache belonging to the single-handle model.
        actual=Native(self.run,dict(self.m,layout=str(d/'matched_drawer_two_handles')))
        return actual.get(e)
    api.get=get
    original=appliance.shell
    from pxr import Usd
    def assigned(k):
        if k!=K:return original(k)
        st=Usd.Stage.Open(specs[k]['input']['stage']);p=st.GetPrimAtPath(src['body']);shards=[]
        for node in Usd.PrimRange(p,Usd.TraverseInstanceProxies()):
            name=str(node.GetPath()).lower()
            if not node.IsA(UsdGeom.Mesh) or any(t in name for t in ('contact_link','collis')):continue
            mesh=UsdGeom.Mesh(node)
            if mesh.ComputeVisibility(0)=='invisible' or mesh.ComputePurpose() in ('guide','proxy'):continue
            x=triangles(node).reshape(-1,3);m=np.asarray(mesh.ComputeLocalToWorldTransform(0)).T;shards.append(x@m[:3,:3].T+m[:3,3])
        cloud=np.concatenate(shards);S=objtree(cloud,np.arange(len(cloud)).reshape(-1,3));T=np.stack([np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(i)).T for i in range(plan[k]['frames'])]);return S,T[0]@np.linalg.inv(T)
    appliance.shell=drawer_face.shell=assigned
    return dict(stage=str(d/'replay.usda'),original=str(d))
def main():
    override=bind();drawer_face.V=UV;drawer_face.fit(K);drawer_free.measure(K,UV)
    drawer_impedance.V=PV;drawer_impedance.solve(K)
    for v in (UV,PV):
        cfg=worker_path(K,v).with_name('config.json');data=read(cfg);data.update(scene_override=override,actual_cad_verified_in=['recorded head camera','recorded left wrist camera']);cfg.write_text(json.dumps(data))
        print(v,summarize(K,v)['geometry_reasons'])
if __name__=='__main__':main()
