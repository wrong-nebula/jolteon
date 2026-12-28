"""Record an animation while the author's own script or timeline runs, then export its geometry once.

Every `bpy.ops.render.render` call becomes one entry of frames.json instead of a render. Follows
`blender_shader.py` and `blender_export.py` in the script handed to Blender."""
import json
import os
import runpy

JOB = Path(os.environ["JOLTEON_FILM_JOB"])
REAL_OPS = bpy.ops
GEOMETRY = {"MESH", "CURVE", "SURFACE", "FONT", "META"}


def rounded(values):
    return [float(f"{v:.8g}") for v in values]


def plain(value):
    return tuple(value) if hasattr(value, "__len__") and not isinstance(value, str) else value


def graph_state(tree, seen):
    """Every number a frame can change in a shader graph. Links and node settings are assumed fixed."""
    if tree.as_pointer() in seen:
        return seen[tree.as_pointer()]
    state = [len(tree.links)]
    for node in tree.nodes:
        state.extend(plain(pin.default_value) for pin in node.inputs
                     if not pin.is_linked and hasattr(pin, "default_value"))
        if node.type in {"VALUE", "RGB"}:
            state.append(plain(node.outputs[0].default_value))
        elif node.type == "VALTORGB":
            state.extend((e.position, *e.color) for e in node.color_ramp.elements)
        elif node.type == "TEX_SKY":
            state.append((node.sun_elevation, node.sun_rotation))
        elif node.type in {"TEX_IMAGE", "TEX_ENVIRONMENT"}:
            state.append((node.image and node.image.name_full, node.image_user.frame_current))
        elif node.type == "GROUP" and node.node_tree:
            state.append(graph_state(node.node_tree, seen))
    seen[tree.as_pointer()] = tuple(state)
    return seen[tree.as_pointer()]


class Recorder:
    def __init__(self):
        self.scene = None
        self.frames = []
        self.worlds = []
        self.world_ids = {}
        self.materials = {}
        self.shapes = {}
        self.last = {}

    def record(self, filepath):
        scene = bpy.context.scene
        if self.scene is None:
            self.scene = scene.as_pointer()
        elif self.scene != scene.as_pointer():
            raise ValueError("all frames must come from one scene")
        if scene.camera is None:
            raise ValueError("the scene has no active camera")
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        time = scene.frame_current + scene.frame_subframe
        frame = {"time": time, "out": filepath, "camera": self.camera(scene, depsgraph),
                 "objects": {}, "lights": [], "materials": {}}
        used = {}
        for obj in scene.objects:
            hidden = obj.hide_render or all(c.hide_render for c in obj.users_collection if c != scene.collection) \
                and scene.collection not in obj.users_collection
            if obj.type == "LIGHT":
                if not hidden:
                    frame["lights"].append(light_state(obj))
            elif obj.type in GEOMETRY:
                now = None
                if not hidden:
                    evaluated = obj.evaluated_get(depsgraph)
                    self.check_shape(obj, evaluated, time)
                    now = rounded(v for row in evaluated.matrix_world[:3] for v in row)
                    used.update((s.material.name_full, s.material) for s in obj.material_slots if s.material)
                self.delta(frame["objects"], "object", obj.name, now)
            elif obj.type == "EMPTY" and obj.instance_type == "COLLECTION" and not hidden:
                self.check_fixed(obj, rounded(v for row in obj.matrix_world for v in row), "a moving collection instance", time)
        seen = {}
        for name, mat in used.items():
            if mat.node_tree:
                self.delta(frame["materials"], "material", name, self.material(mat, seen))
        frame["world"] = self.world(scene, seen)
        self.frames.append(frame)

    def delta(self, target, kind, name, value):
        """Store what differs from the previous frame. Objects start hidden."""
        if self.last.get((kind, name)) != value:
            self.last[kind, name] = value
            target[name] = value

    def check_fixed(self, obj, state, what, time):
        if self.shapes.setdefault(obj.name, state) != state:
            raise ValueError(f"{obj.name}: {what} (frame {time:g}) cannot be animated without a new export")

    def check_shape(self, obj, evaluated, time):
        # A deformation inside unchanged bounds goes unnoticed. Hashing the vertices would catch it, at a cost per frame.
        state = (obj.data.name_full, [round(v, 4) for c in evaluated.bound_box for v in c],
                 [s.material and s.material.name_full for s in obj.material_slots])
        self.check_fixed(obj, state, "a changing mesh or material slot", time)

    def camera(self, scene, depsgraph):
        cam = scene.camera.evaluated_get(depsgraph)
        render, data = scene.render, cam.data
        projection = cam.calc_matrix_camera(depsgraph, x=render.resolution_x, y=render.resolution_y,
                                            scale_x=render.pixel_aspect_x, scale_y=render.pixel_aspect_y)
        rotation = cam.matrix_world.to_quaternion()
        state = dict(camera_optics(scene), near=data.clip_start, far=data.clip_end,
                     pos=list(cam.matrix_world.translation), dir=list(rotation @ Vector((0, 0, -1))),
                     up=list(rotation @ Vector((0, 1, 0))))
        if data.type == "ORTHO":
            state["ortho_scale"] = 2 / projection[0][0]
        elif data.type == "PERSP":
            state["fov_y_deg"] = math.degrees(2 * math.atan(1 / projection[1][1]))
        else:
            raise ValueError(f"{scene.camera.name}: {data.type} cameras are not supported")
        return state

    def material(self, mat, seen):
        """Index of the material's current state."""
        states = self.materials.setdefault(mat.name_full, {})
        key = graph_state(mat.node_tree, seen)
        if key not in states:
            try:
                program = SurfaceProgram(mat)
            except Unsupported as reason:
                program = reason
            states[key] = (len(states), program)
        return states[key][0]

    def world(self, scene, seen):
        world = scene.world
        key = (world and world.name_full, world and world.node_tree and graph_state(world.node_tree, seen))
        if key not in self.world_ids:
            self.world_ids[key] = len(self.worlds)
            names = ("jolteon_world", "jolteon_world_env", "jolteon_world_sky", "jolteon_world_volume")
            path = JOB / f"sky{len(self.worlds)}.glb"
            export_world_lighting(scene, path, set())
            state = {}
            for name in names:
                if name in scene:
                    value = scene[name]
                    state[name] = value.to_dict() if hasattr(value, "to_dict") else list(value)
                    del scene[name]
            env = state.get("jolteon_world_env")
            if env and "path" not in env:
                env["path"] = str(path.with_suffix(".world" + env.pop("sidecar_ext")))
            self.worlds.append(state)
        return self.world_ids[key]

    # -- export -----------------------------------------------------------------------------

    def animated_materials(self):
        """Replace materials that change over time by constants plus one program per state."""
        programs, seen = {}, {}
        for name, states in self.materials.items():
            # The exporter reads the material as the script left it, which may differ from the frames that show it.
            self.material(bpy.data.materials[name], seen)
            if len(states) == 1:
                continue
            states = [program for _, program in states.values()]
            broken = next((p for p in states if isinstance(p, Unsupported)), None)
            if broken:
                raise ValueError(f"{name}: animated material: {broken}")
            first = max(states, key=lambda p: len(p.textured))
            for key, value in first.fixed.items():
                if any(p.fixed.get(key) != value for p in states):
                    raise ValueError(f"{name}: animated Principled '{key}' is not supported")
            if any(not p.textured >= first.textured - {"emission"} for p in states):
                raise ValueError(f"{name}: animated texture links are not supported")
            names = set().union(*(p.driven() for p in states))
            names |= {n for n in first.values if len({repr(p.values[n]) for p in states}) > 1}
            if not names:
                continue
            programs[name] = [p.source_text(names) for p in states]
            mat = bpy.data.materials[name]
            apply_program(mat, first, names, programs[name][0])
        return programs

    def finish(self):
        global SCENE
        if not self.frames:
            raise ValueError("the script rendered no frames: it never called bpy.ops.render.render")
        SCENE = scene = bpy.context.scene
        if self.scene != scene.as_pointer():
            raise ValueError("the recorded scene is no longer active")
        shown = {name for frame in self.frames for name, state in frame["objects"].items() if state}
        for obj in scene.objects:
            if obj.type in GEOMETRY:
                obj.hide_render = obj.name not in shown
                if obj.name in shown and not obj.visible_get():
                    raise ValueError(f"{obj.name}: rendered, but hidden in the viewport")
        programs = self.animated_materials()
        for frame in self.frames:
            frame["materials"] = {k: v for k, v in frame["materials"].items() if k in programs}
        export(JOB / "scene.glb", programmed={bpy.data.materials[n] for n in programs}, film=True)
        render = scene.render
        percent = render.resolution_percentage / 100
        film = {"fps": render.fps / render.fps_base, "motion_blur": render.use_motion_blur,
                "shutter": render.motion_blur_shutter,
                "resolution": [int(render.resolution_x * percent), int(render.resolution_y * percent)],
                "worlds": self.worlds, "programs": programs, "frames": self.frames}
        (JOB / "frames.json").write_text(json.dumps(film, allow_nan=False), encoding="utf-8")


def light_state(obj):
    light = obj.data
    power, color, smooth, supported = light_emission(obj)
    if not supported:
        raise ValueError(f"{obj.name}: unsupported light nodes")
    state = area_light(obj, power, color, smooth) if light.type == "AREA" else {
        "name": obj.name, "pos": list(obj.matrix_world.translation), "color": color, "power": power, "smooth": smooth,
        "dir": list(obj.matrix_world.to_quaternion() @ Vector((0, 0, -1))), "up": [0, 0, 1], "shape": light.type,
        "radius": getattr(light, "shadow_soft_size", 0), "glossy_visible": bool(obj.visible_glossy)}
    if light.type == "SUN":
        state["angle_deg"] = math.degrees(light.angle)
    elif light.type == "SPOT":
        state.update(spot_angle=light.spot_size, spot_blend=light.spot_blend)
    return state


class RenderOps:
    def __init__(self, recorder):
        self.recorder = recorder

    def __getattr__(self, name):
        return getattr(REAL_OPS.render, name)

    def render(self, *context, animation=False, write_still=False, **_):
        # The recorder itself renders gradient skies, so it needs the real operator back.
        bpy.ops = REAL_OPS
        try:
            scene = bpy.context.scene
            if animation:
                for number in range(scene.frame_start, scene.frame_end + 1, scene.frame_step):
                    scene.frame_set(number)
                    self.recorder.record(scene.render.frame_path(frame=number))
            else:
                path = Path(bpy.path.abspath(scene.render.filepath))
                extension = scene.render.file_extension
                if scene.render.use_file_extension and path.suffix.lower() != extension:
                    path = path.with_name(path.name + extension)
                self.recorder.record(str(path) if write_still else None)
        finally:
            bpy.ops = Ops(self.recorder)
        return {"FINISHED"}


class Ops:
    """Stand-in for `bpy.ops` that survives `read_factory_settings`, unlike a registered handler."""

    def __init__(self, recorder):
        self.render = RenderOps(recorder)

    def __getattr__(self, name):
        return getattr(REAL_OPS, name)


def record_film():
    recorder = Recorder()
    script = os.environ.get("JOLTEON_FILM_SCRIPT")
    if script:
        sys.path.insert(0, str(Path(script).parent))
        bpy.ops = Ops(recorder)
        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit as stop:
            if stop.code:
                raise
        finally:
            bpy.ops = REAL_OPS
    else:
        first, last, step = (int(v) for v in os.environ["JOLTEON_FILM_FRAMES"].split(","))
        for number in range(first, last + 1, step):
            bpy.context.scene.frame_set(number)
            recorder.record(None)
    recorder.finish()


record_film()
