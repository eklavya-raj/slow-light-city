# blender -b -P blender_views.py -- <glb> <out_prefix>
# renders the model from +Z, +X, -Z, -X (glTF axes) and from above, workbench with textures
import sys
import math
import bpy
from mathutils import Vector

glb, out = sys.argv[sys.argv.index('--') + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
sc = bpy.context.scene
objs = [o for o in sc.objects if o.type == 'MESH']
lo = Vector((1e30,) * 3)
hi = Vector((-1e30,) * 3)
for o in objs:
    for c in o.bound_box:
        w = o.matrix_world @ Vector(c)
        lo = Vector(map(min, lo, w))
        hi = Vector(map(max, hi, w))
ctr = (lo + hi) / 2
ext = hi - lo
sc.render.engine = 'BLENDER_WORKBENCH'
sc.display.shading.light = 'STUDIO'
sc.display.shading.color_type = 'TEXTURE'
sc.render.resolution_x = 480
sc.render.resolution_y = 480
sc.render.film_transparent = False
sc.world = bpy.data.worlds.new('w')
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = 'ORTHO'
cam.data.clip_end = 1e5
R = ext.length * 2
# blender axes: gltf +Z -> blender -Y, gltf +X -> blender +X, gltf +Y -> blender +Z
views = {'pZ': Vector((0, -1, 0)), 'pX': Vector((1, 0, 0)), 'nZ': Vector((0, 1, 0)), 'nX': Vector((-1, 0, 0)), 'top': Vector((0, 0, 1))}
for name, d in views.items():
    cam.location = ctr + d * R
    cam.rotation_euler = (-d).to_track_quat('-Z', 'Y' if name != 'top' else 'Y').to_euler()
    if name == 'top':
        cam.rotation_euler = (0, 0, 0)
    side = max(ext.z, ext.x if abs(d.y) > 0.5 else ext.y) if name != 'top' else max(ext.x, ext.y)
    cam.data.ortho_scale = side * 1.1
    sc.render.filepath = f'{out}_{name}.png'
    bpy.ops.render.render(write_still=True)
print('EXTENT', tuple(round(v, 3) for v in ext))
