"""Persist per-task transfer requirements and explicit interaction modes for the pending queue."""
from pathlib import Path
import json
from prepare import A
ROOT=A/'affordance-review'
PROFILES={
 'slender_precision_pinch':dict(load_digits=['thumb','index'],contact_region='accessible shaft cross-section near a stable load-bearing region; not automatically the narrowest point',finger_behavior='coupled relaxed flexion for middle, ring and little fingers',orientation='thumb and index normals oppose across the shaft',normal_validation='actual object SDF normals at contacting pads; dot < -0.6 screening threshold',contact_target_centroid_error_max_mm=3,physics='normal opposition alone is insufficient; passive acquisition, force/torque stability and slip checks required'),
 'cloth_edge_pinch':dict(load_digits=['thumb','index'],contact_region='exposed material corner or edge',finger_behavior='coherent relaxed remaining fingers',orientation='finger pads oppose across cloth thickness',tracking='material vertex coordinates through deformation'),
 'handle_wrap':dict(load_digits=['thumb','index','middle','ring'],contact_region='middle of handle with sufficient aperture clearance',finger_behavior='coordinated closure around both sides of handle',orientation='palm closes against handle and thumb opposes fingers'),
 'four_finger_hook_pull':dict(load_digits=['index','middle','ring','little'],contact_region='reachable underside or interior of drawer grip',finger_behavior='four fingers curl together with bounded differences',orientation='finger pads face against pulling direction'),
 'palm_push':dict(load_digits=['palm'],contact_region='accessible exterior face',finger_behavior='coherent extension and mild flexion',orientation='palm normal opposes surface normal'),
 'opposed_flat_pads':dict(load_digits=['thumb','index','middle'],contact_region='accessible edge of thin part',finger_behavior='long fingers near planar with coordinated slight flexion',orientation='thumb opposes finger pads across thickness'),
 'palmar_cuboid':dict(load_digits=['thumb','index','middle','palm'],contact_region='opposed reachable faces and upper support area',finger_behavior='coherent wrap with shape-dependent adaptation',orientation='approach from above and oppose side surfaces'),
 'bilateral_rim':dict(load_digits=['thumb','index','middle','ring'],contact_region='measured inner and outer faces of each side rim',finger_behavior='coordinated closure around actual rim thickness',orientation='one hand per tray end',validation='free tray with separate passive payloads'),
 'cylindrical_wrap':dict(load_digits=['thumb','index','middle','ring','palm'],contact_region='accessible cylinder or neck of sufficient radius',finger_behavior='coupled flexion around cylinder with opposed thumb',orientation='wrist selected from forearm reach and tilt direction'),
 'body_wrap_keep_handle_free':dict(load_digits=['thumb','index','middle','ring'],contact_region='accessible cup body opposite the hanging handle',finger_behavior='coherent wrap around wall without reaching into the cup',orientation='leave the handle and rack insertion corridor unobstructed'),
 'opposed_rotational_contact':dict(load_digits=['thumb','index','middle'],contact_region='sides of rotating control',finger_behavior='opposed pad contact and smooth rotation',orientation='normal opposition with tangential force compatible with hinge axis'),
}
def main():
    rows=json.loads((ROOT/'audit.json').read_text())
    for row in rows:
        if row['human_approved']:continue
        out=ROOT/'configs';out.mkdir(exist_ok=True)
        cfg=dict(schema_version=1,task=row['task'],reference_episode=row['episode'],parent_worker_sha256=row['worker_sha256'],state='pending_validation',source_camera_policy='exact episode camera extrinsics and intrinsics',source_time_policy='exact recorded frames and object transforms',events=[])
        for e in row['events']:
            recipe=PROFILES.get(e['intent'])
            cfg['events'].append(dict(event=e['event'],side=e['side'],object=e['object'],profile=e['intent'],rule=recipe,state='requires_geometry_and_intent_review' if recipe is None else 'requires_geometry_fit_and_validation',geometry_source='episode object mesh, articulation and material trajectory',world_grasp_coordinates=None))
        cfg['validation']=dict(native_joint_limits='same calibrated Worker limits as the approved review',finger_triangle_intersection_frames=0,required_contact_coverage=.95,skin_penetration_max_mm=4,wrist_acceleration_max_mm_frame2=14,elbow_lateral_step_max_mm=8,official_camera_sha_match=True,all_scene_geometry_collision_required=True,free_object_test_required=True,visual_views=['official','front'],held_out_episode_required=True,rigid_layout_equivariance_required=True)
        cfg['reproduction']=dict(solved_episode='worker.npz and geometry-dependent contact choices',transfer='re-extract geometry, choose contact region, solve reach and fingers, validate every new episode',randomization='after successful geometry solve, keep semantic contacts and camera provenance')
        path=out/(row['task']+'.json')
        # Regenerating the task queue must not discard completed reviews or a
        # task's resolved solver recipe. Fail if the source episode has changed.
        if path.exists():
            previous=json.loads(path.read_text())
            assert previous['parent_worker_sha256']==cfg['parent_worker_sha256'], 'Source changed: '+row['task']
            # This manifest is the durable per-task record. A whitelist used
            # to drop newly added geometry/provenance/solver fields whenever
            # the queue was regenerated. Fill defaults, preserve all evidence.
            for name,value in cfg.items():previous.setdefault(name,value)
            for name,value in cfg['validation'].items():previous['validation'].setdefault(name,value)
            assert len(previous['events'])==len(cfg['events']), 'Event count changed: '+row['task']
            for saved,current in zip(previous['events'],cfg['events']):
                assert all(saved[k]==current[k] for k in ('event','object','side')), 'Event binding changed: '+row['task']
                for name,value in current.items():saved.setdefault(name,value)
            cfg=previous
        path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    (ROOT/'profiles.json').write_text(json.dumps(PROFILES,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
