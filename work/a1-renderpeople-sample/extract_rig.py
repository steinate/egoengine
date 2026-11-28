"""Run inside Blender to extract the source vertices, UVs, weights and anatomical landmarks."""
from pathlib import Path
import bpy
import numpy as np
import sys

source, target = map(Path, sys.argv[sys.argv.index("--") + 1:])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=str(source), use_anim=False)
rig, = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
mesh, = [o for o in bpy.context.scene.objects if o.type == "MESH"]
names = [b.name for b in rig.data.bones]
joints = np.array([rig.matrix_world @ b.head_local for b in rig.data.bones])
vertices = np.array([mesh.matrix_world @ v.co for v in mesh.data.vertices])
weights = np.zeros((len(vertices), len(names)), np.float32)
for vertex in mesh.data.vertices:
    for group in vertex.groups:
        name = mesh.vertex_groups[group.group].name
        if name in names:
            weights[vertex.index, names.index(name)] = group.weight
mesh.data.calc_loop_triangles()
faces = np.array([t.vertices[:] for t in mesh.data.loop_triangles])
uv_layer = mesh.data.uv_layers.active.data
uv = np.array([[list(uv_layer[i].uv) for i in t.loops] for t in mesh.data.loop_triangles])
# The official head camera sits inside the character. Use the native first-person
# arm surfaces, from upper arms through the finger pads, with their original UVs.
arms = [i for i,name in enumerate(names) if name.startswith(('upperarm','lowerarm','hand','thumb','index','middle','ring','pinky'))]
on_arm = weights[:,arms].sum(1)
keep = np.min(on_arm[faces], axis=1) > .48
indices, tri = np.unique(faces[keep], return_inverse=True)
weight = weights[indices][:,arms];weight /= weight.sum(1,keepdims=True)
np.savez_compressed(target, vertices=vertices[indices], tri=tri.reshape(-1,3),
    weights=weight, joints=joints, names=names, arms=arms, uv=uv[keep].astype('f4'))
print('Exported',len(indices),'arm vertices from',source,flush=True)
