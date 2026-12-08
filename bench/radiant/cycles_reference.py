import sys
import time

import bpy

out, w, h, samples, seed = sys.argv[sys.argv.index("--") + 1 :]
s = bpy.context.scene
cam = s.camera
if not cam:
    import math

    from mathutils import Vector

    vertices = [
        o.matrix_world @ Vector(v)
        for o in s.objects
        if o.type == "MESH"
        for v in o.bound_box
    ]
    low = Vector([min(v[k] for v in vertices) for k in range(3)])
    high = Vector([max(v[k] for v in vertices) for k in range(3)])
    center = (high + low) * 0.5
    az, el = map(math.radians, (32, 22))
    direction = Vector(
        (math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))
    )
    distance = (high - low).length * 0.5 / (math.sin(math.radians(20)) * 0.72)
    bpy.ops.object.camera_add(location=center + distance * direction)
    cam = bpy.context.object
    cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    cam.data.sensor_fit = "VERTICAL"
    cam.data.lens = cam.data.sensor_height / (2 * math.tan(math.radians(20)))
    s.camera = cam

s.render.engine = "CYCLES"
s.render.threads_mode = "FIXED"
s.render.threads = 8
s.cycles.device = "CPU"
s.cycles.samples = int(samples)
# Some production files animate the sampler seed. Mute only that channel.
animation = s.animation_data
if animation and animation.action:
    for layer in animation.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                if bag.slot_handle == animation.action_slot_handle:
                    for curve in bag.fcurves:
                        if curve.data_path == "cycles.seed":
                            curve.mute = True
s.cycles.seed = int(seed)
s.cycles.use_animated_seed = False
s.cycles.use_adaptive_sampling = False
s.cycles.use_denoising = False
for layer in s.view_layers:
    layer.cycles.use_denoising = False
if not any(layer.use for layer in s.view_layers):
    bpy.context.view_layer.use = True
s.render.use_persistent_data = False
s.render.resolution_x = int(w)
s.render.resolution_y = int(h)
s.render.resolution_percentage = 100
s.render.use_border = False
s.render.use_compositing = False
s.render.use_sequencer = False
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_depth = "8"
s.frame_set(s.frame_current, subframe=s.frame_subframe)
assert s.cycles.seed == int(seed) and s.cycles.samples == int(samples)
start = time.perf_counter()

bpy.ops.render.render()

print("BENCH_RENDER_SECONDS", time.perf_counter() - start)
bpy.data.images["Render Result"].save_render(out, scene=s)
