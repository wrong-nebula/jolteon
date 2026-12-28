"""Translate Blender shader graphs that depend on the ray, the view distance, object space or time
into Jolteon surface programs. Nothing here edits a node tree except `apply_program`.
`blender_export.py` follows this file in the same script and supplies `standard_texture`."""
import math

import bpy

# Principled inputs a surface program can drive: program variable, value without a texture.
PROGRAM_INPUTS = {"Base Color": "base", "Roughness": "rough", "Metallic": "metallic",
                  "Coat Weight": "coat", "IOR": "ior"}


class Unsupported(ValueError):
    pass


def is_text(value):
    return isinstance(value, str)


def components(value):
    return value if isinstance(value, tuple) else (value,) * 3


def fold(fn, *values):
    """Evaluate constants per component; scalars stay scalars."""
    if any(isinstance(v, tuple) for v in values):
        return tuple(fn(*c) for c in zip(*(components(v) for v in values)))
    return fn(*values)


def smooth(t):
    return t * t * (3 - 2 * t)


def smoother(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


class SurfaceProgram:
    """The visible surface of one material as constants and program expressions."""

    def __init__(self, mat):
        self.mat = mat
        self.base = None
        self.textured = set()
        self.statements = []
        self.memo = {}
        self.names = {}
        self.inline = 0
        self.position = "obj"
        output = mat.node_tree.get_output_node("CYCLES") or mat.node_tree.get_output_node("ALL")
        if not output or not output.inputs["Surface"].is_linked:
            raise Unsupported("no surface shader")
        if output.inputs["Displacement"].is_linked or output.inputs["Volume"].is_linked:
            raise Unsupported("displacement and volume need the static exporter")
        weight, emission = self.closure(output.inputs["Surface"], None)
        self.values = {"weight": weight, "emission": emission}
        self.fixed = {}
        if self.base:
            self.principled_values()
        elif weight != 0:
            raise Unsupported("no Principled BSDF")

    # -- expressions ------------------------------------------------------------------------

    def text(self, value):
        if is_text(value):
            return value
        if isinstance(value, tuple):
            if len(set(value)) == 1:
                return self.text(value[0])
            return self.name(f"rgb({','.join(f'{v:.9g}' for v in value)})")
        if not math.isfinite(value):
            raise Unsupported("a node value is not finite")
        return self.name(f"{value:.9g}")

    def name(self, expression):
        """Name a pure expression so that later uses do not repeat its instructions."""
        if self.inline:
            return self.names.get(expression, expression)
        if expression not in self.names:
            self.names[expression] = f"t{len(self.names)}"
            self.statements.append(f"{self.names[expression]}={expression}")
        return self.names[expression]

    def call(self, name, *values, constant=None):
        if constant and not any(is_text(v) for v in values):
            return fold(constant, *values)
        return self.name(f"{name}({','.join(self.text(v) for v in values)})")

    def add(self, a, b):
        if not is_text(a) and not is_text(b):
            return fold(lambda x, y: x + y, a, b)
        if a in (0, (0, 0, 0)):
            return b
        if b in (0, (0, 0, 0)):
            return a
        return self.name(f"({self.text(a)}+{self.text(b)})")

    def sub(self, a, b):
        if not is_text(a) and not is_text(b):
            return fold(lambda x, y: x - y, a, b)
        return a if b in (0, (0, 0, 0)) else self.name(f"({self.text(a)}-{self.text(b)})")

    def mul(self, a, b):
        if not is_text(a) and not is_text(b):
            return fold(lambda x, y: x * y, a, b)
        if a in (0, (0, 0, 0)) or b in (0, (0, 0, 0)):
            return 0.0
        if a in (1, (1, 1, 1)):
            return b
        if b in (1, (1, 1, 1)):
            return a
        return self.name(f"({self.text(a)}*{self.text(b)})")

    def div(self, a, b):
        if not is_text(b):
            return self.mul(a, fold(lambda y: 1 / y if y else 0.0, b))
        return self.name(f"({self.text(a)}/{self.text(b)})")

    def low(self, a, b):
        return self.call("min", a, b, constant=min)

    def high(self, a, b):
        return self.call("max", a, b, constant=max)

    def clamp(self, value):
        return value if value in ("backfacing", "camera_ray") else self.low(self.high(value, 0.0), 1.0)

    def mix(self, factor, a, b):
        return a if a == b else self.add(a, self.mul(self.sub(b, a), factor))

    # -- node graph -------------------------------------------------------------------------

    def source(self, pin, scope):
        """Follow reroutes and group boundaries: (output socket, scope) or (None, input socket)."""
        while True:
            links = [link for link in pin.links if link.is_valid and not link.is_muted]
            if not links:
                return None, pin
            out = links[0].from_socket
            node = out.node
            if node.mute:
                raise Unsupported(f"muted node '{node.name}'")
            if node.type == "REROUTE":
                pin = node.inputs[0]
            elif node.type == "GROUP_INPUT" and scope:
                group, scope = scope
                pin = next(i for i in group.inputs if i.identifier == out.identifier)
            elif node.type == "GROUP" and node.node_tree:
                output = next((n for n in node.node_tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output), None)
                if not output:
                    raise Unsupported(f"group '{node.name}' has no output")
                pin = next(i for i in output.inputs if i.identifier == out.identifier)
                scope = (node, scope)
            else:
                return out, scope

    def value(self, pin, scope):
        out, where = self.source(pin, scope)
        if out is None:
            value = where.default_value
            result, kind = (tuple(value)[:3] if hasattr(value, "__len__") else float(value)), where.type
        else:
            key = (out.node.as_pointer(), out.identifier, self.scope_key(where), self.position)
            if key not in self.memo or self.inline:
                self.memo[key] = self.node(out, where)
            result, kind = self.memo[key], out.type
        if pin.type == "VALUE" and kind in {"RGBA", "VECTOR"}:
            weights = (0.2126390059, 0.7151686788, 0.0721923154) if kind == "RGBA" else (1 / 3,) * 3
            if not is_text(result):
                return sum(a * b for a, b in zip(components(result), weights))
            return self.name(f"dot({result},{self.text(weights)})")
        return result

    @staticmethod
    def scope_key(scope):
        key = []
        while scope:
            key.append(scope[0].as_pointer())
            scope = scope[1]
        return tuple(key)

    def part(self, value, axis):
        return components(value)[axis] if not is_text(value) else self.name(f"{'xyz'[axis]}({value})")

    def vector(self, pin, scope):
        if self.source(pin, scope)[0] is None:
            raise Unsupported(f"'{pin.node.name}' uses generated coordinates; connect a Texture Coordinate node")
        return self.value(pin, scope)

    def node(self, out, scope):
        node = out.node
        pins = node.inputs
        get = lambda pin: self.value(pin, scope)
        kind = node.type
        if kind == "VALUE":
            return float(out.default_value)
        if kind == "RGB":
            return tuple(out.default_value)[:3]
        if kind == "TEX_COORD" and out.name == "Object" and not node.object and not node.from_instancer:
            return self.position
        if self.position != "obj" and kind in {"TEX_COORD", "UVMAP", "NEW_GEOMETRY"}:
            raise Unsupported(f"bump height reads '{out.name}'; only object coordinates can be differentiated")
        if kind == "TEX_COORD" and out.name == "UV" or kind == "UVMAP":
            # glTF flips V. Other UV layers than the exported first one are not available.
            return self.name("rgb(x(uv),1-y(uv),0)")
        if kind == "NEW_GEOMETRY" and out.name in {"Backfacing", "Position", "Normal"}:
            return {"Backfacing": "backfacing", "Position": "pos", "Normal": "normal"}[out.name]
        if kind == "LIGHT_PATH" and out.name in {"Is Camera Ray", "Ray Length"}:
            return {"Is Camera Ray": "camera_ray", "Ray Length": "ray_length"}[out.name]
        if kind == "CAMERA" and out.name == "View Distance":
            # Exact on camera rays. Reflections see the length of their own segment instead.
            return "ray_length"
        if kind == "SEPXYZ" or kind == "SEPARATE_COLOR" and node.mode == "RGB":
            return self.part(get(pins[0]), list(node.outputs).index(out))
        if kind == "COMBXYZ" or kind == "COMBINE_COLOR" and node.mode == "RGB":
            parts = [get(pin) for pin in pins[:3]]
            if any(is_text(p) for p in parts):
                return self.name(f"rgb({','.join(self.text(p) for p in parts)})")
            return tuple(parts)
        if kind == "MAPPING" and node.vector_type in {"POINT", "VECTOR"}:
            if get(pins["Rotation"]) != (0, 0, 0):
                raise Unsupported(f"rotation in mapping '{node.name}'")
            moved = self.mul(get(pins["Vector"]), get(pins["Scale"]))
            return moved if node.vector_type == "VECTOR" else self.add(moved, get(pins["Location"]))
        if kind == "MATH":
            result = self.math(node, [get(pin) for pin in pins if pin.enabled])
            return self.clamp(result) if node.use_clamp else result
        if kind == "VECT_MATH":
            a, b = get(pins[0]), get(pins[1])
            simple = {"ADD": self.add, "SUBTRACT": self.sub, "MULTIPLY": self.mul, "DIVIDE": self.div,
                      "MINIMUM": self.low, "MAXIMUM": self.high}
            if node.operation in simple:
                return simple[node.operation](a, b)
            if node.operation == "SCALE":
                return self.mul(a, get(pins["Scale"]))
            if node.operation in {"DOT_PRODUCT", "LENGTH"}:
                call = [f"dot({self.text(a)},{self.text(b)})", f"length({self.text(a)})"]
                return self.name(call[node.operation == "LENGTH"])
        if kind == "MAP_RANGE" and node.data_type == "FLOAT":
            return self.map_range(node, get)
        if kind == "MIX" and node.data_type in {"FLOAT", "RGBA", "VECTOR"} and node.blend_type == "MIX":
            live = [pin for pin in pins if pin.enabled]
            factor, a, b = (get(pin) for pin in live)
            return self.mix(self.clamp(factor) if node.clamp_factor else factor, a, b)
        if kind == "TEX_NOISE":
            return self.noise(node, get, scope)
        if kind == "TEX_VORONOI":
            return self.voronoi(node, out, get, scope)
        raise Unsupported(f"node '{node.name}' ({kind}, output '{out.name}')")

    def math(self, node, v):
        op = node.operation
        table = {"ADD": self.add, "SUBTRACT": self.sub, "MULTIPLY": self.mul, "DIVIDE": self.div,
                 "MINIMUM": self.low, "MAXIMUM": self.high}
        if op in table:
            return table[op](*v)
        if op == "MULTIPLY_ADD":
            return self.add(self.mul(v[0], v[1]), v[2])
        if op == "POWER":
            return self.call("pow", *v, constant=lambda x, y: x ** y if x > 0 else 0.0)
        calls = {"EXPONENT": ("exp", math.exp), "SINE": ("sin", math.sin), "COSINE": ("cos", math.cos),
                 "ABSOLUTE": ("abs", abs), "FLOOR": ("floor", math.floor), "FRACT": ("fract", lambda x: x - math.floor(x))}
        if op in calls:
            return self.call(calls[op][0], v[0], constant=calls[op][1])
        if op == "SQRT":
            return self.call("pow", v[0], 0.5, constant=lambda x, y: max(x, 0) ** y)
        if op == "PINGPONG" and not is_text(v[1]):
            if v[1] == 0:
                return 0.0
            phase = self.call("fract", self.div(self.sub(v[0], v[1]), 2 * v[1]), constant=lambda x: x - math.floor(x))
            return self.call("abs", self.sub(self.mul(phase, 2 * v[1]), v[1]), constant=abs)
        raise Unsupported(f"math operation {op} in '{node.name}'")

    def map_range(self, node, get):
        v, a, b, lo, hi = (get(node.inputs[name]) for name in ("Value", "From Min", "From Max", "To Min", "To Max"))
        t = self.div(self.sub(v, a), self.sub(b, a))
        curve = node.interpolation_type
        if curve == "LINEAR":
            t = self.clamp(t) if node.clamp else t
        elif curve in {"SMOOTHSTEP", "SMOOTHERSTEP"}:
            t = self.clamp(t)
            if not is_text(t):
                t = (smooth if curve == "SMOOTHSTEP" else smoother)(t)
            elif curve == "SMOOTHSTEP":
                t = self.mul(self.mul(t, t), self.sub(3.0, self.mul(t, 2.0)))
            else:
                poly = self.add(self.mul(self.sub(self.mul(t, 6.0), 15.0), t), 10.0)
                t = self.mul(self.mul(self.mul(t, t), t), poly)
        else:
            raise Unsupported(f"{curve} map range '{node.name}'")
        return self.add(self.mul(t, self.sub(hi, lo)), lo)

    def noise(self, node, get, scope):
        pins = node.inputs
        if (node.noise_dimensions != "4D" or node.noise_type != "FBM" or not node.normalize
                or get(pins["Roughness"]) != 0.5 or get(pins["Lacunarity"]) != 2 or get(pins["Distortion"]) != 0):
            raise Unsupported(f"noise '{node.name}': only normalized 4D fBM with roughness 0.5, lacunarity 2, no distortion")
        scale = get(pins["Scale"])
        return self.name(f"noise4({self.text(self.mul(self.vector(pins['Vector'], scope), scale))},"
                         f"{self.text(self.mul(get(pins['W']), scale))},{self.text(get(pins['Detail']))})")

    def voronoi(self, node, out, get, scope):
        pins = node.inputs
        if (node.voronoi_dimensions != "4D" or node.feature != "SMOOTH_F1" or node.distance != "EUCLIDEAN"
                or node.normalize or out.name != "Distance" or get(pins["Detail"]) != 0 or get(pins["Randomness"]) != 1):
            raise Unsupported(f"voronoi '{node.name}': only the 4D Smooth F1 Euclidean distance without detail")
        scale = get(pins["Scale"])
        return self.name(f"voronoi4({self.text(self.mul(self.vector(pins['Vector'], scope), scale))},"
                         f"{self.text(self.mul(get(pins['W']), scale))},{self.text(get(pins['Smoothness']))})")

    # -- closures ---------------------------------------------------------------------------

    def closure(self, pin, scope):
        """(share of the Principled BSDF, emitted colour) of a shader socket."""
        out, where = self.source(pin, scope)
        if out is None:
            return 0.0, 0.0
        node = out.node
        if node.type == "EMISSION":
            return 0.0, self.mul(self.value(node.inputs["Color"], where), self.value(node.inputs["Strength"], where))
        if node.type == "BSDF_PRINCIPLED":
            if self.base and self.base != node or where is not None:
                raise Unsupported("several Principled BSDFs, or one inside a node group")
            self.base = node
            color, strength = node.inputs["Emission Color"], self.value(node.inputs["Emission Strength"], where)
            if color.is_linked and strength != 0 and standard_texture(color):
                self.textured.add("emission")
                return 1.0, self.mul("emission", strength)
            return 1.0, self.mul(self.value(color, where) if strength != 0 else 0.0, strength)
        if node.type == "ADD_SHADER":
            parts = [self.closure(p, where) for p in node.inputs]
            return self.add(parts[0][0], parts[1][0]), self.add(parts[0][1], parts[1][1])
        if node.type == "MIX_SHADER":
            factor = self.clamp(self.value(node.inputs[0], where))
            weight_a, light_a = self.closure(node.inputs[1], where)
            # A shader selected by the factor is skipped, not just multiplied by zero.
            self.inline += is_text(factor)
            weight_b, light_b = self.closure(node.inputs[2], where)
            self.inline -= is_text(factor)
            if is_text(factor) and is_text(light_b) and ("4(" in light_b):
                light_b = self.name(f"gate({factor},{light_b})")
            rest = self.sub(1.0, factor)
            return (self.add(self.mul(weight_a, rest), self.mul(weight_b, factor)),
                    self.add(self.mul(light_a, rest), self.mul(light_b, factor)))
        raise Unsupported(f"shader '{node.name}' ({node.type})")

    def principled_values(self):
        for pin in self.base.inputs:
            if not pin.enabled or pin.name in {"Emission Color", "Emission Strength", "Weight"}:
                continue
            if pin.name == "Normal":
                self.values["normal"] = self.normal(pin)
            elif pin.is_linked and pin.name in {"Base Color", "Roughness", "Metallic", "Alpha"} and standard_texture(pin):
                self.textured.add(pin.name)
            elif pin.name in PROGRAM_INPUTS:
                self.values[PROGRAM_INPUTS[pin.name]] = self.value(pin, None)
            elif pin.is_linked:
                value = self.value(pin, None)
                if is_text(value):
                    raise Unsupported(f"linked Principled '{pin.name}'")
                self.fixed[pin.name] = value
            elif hasattr(pin, "default_value"):
                value = pin.default_value
                self.fixed[pin.name] = tuple(value) if hasattr(value, "__len__") else value

    def normal(self, pin):
        out, where = self.source(pin, None)
        if out is None:
            return "normal"
        node = out.node
        if node.type == "NORMAL_MAP" and node.inputs["Color"].is_linked and standard_texture(node.inputs["Color"]):
            self.textured.add("Normal")
            return "normal"
        if node.type != "BUMP" or self.source(node.inputs["Normal"], where)[0] is not None:
            raise Unsupported(f"normal from '{node.name}' ({node.type})")
        strength = self.value(node.inputs["Strength"], where)
        distance = self.value(node.inputs["Distance"], where)
        scale = fold(lambda x: -x, distance) if node.invert and not is_text(distance) else distance
        heights = []
        for self.position in ("obj", "obj_dx", "obj_dy"):
            heights.append(self.text(self.mul(self.value(node.inputs["Height"], where), scale)))
        self.position = "obj"
        if heights[0] == heights[1]:
            return "normal"
        bumped = self.name(f"bump({','.join(heights)})")
        return self.name(f"mix(normal,{bumped},{self.text(self.clamp(strength))})")

    # -- output -----------------------------------------------------------------------------

    def driven(self):
        """Program variables that cannot stay plain material constants."""
        same = {"emission": "emission", "normal": "normal"}
        names = {k for k, v in self.values.items() if is_text(v) and v != same.get(k)}
        return names | ({"weight"} if self.values["weight"] != 1 else set())

    def source_text(self, names):
        """Program assigning `names`; normal comes last because the others may read it."""
        order = sorted(names & self.values.keys(), key=lambda n: (n in {"normal", "weight"}, n))
        finals = [f"{n}={self.text(self.values[n])}" for n in order]
        return ";".join(self.statements + finals)


def apply_program(mat, program, names, source):
    """Leave glTF the constants and plain textures, and let the program drive the rest."""
    tree = mat.node_tree
    output = tree.get_output_node("CYCLES") or tree.get_output_node("ALL")
    pbr = program.base
    if pbr is None:
        pbr = tree.nodes.new("ShaderNodeBsdfPrincipled")
        pbr.inputs["Base Color"].default_value = (0, 0, 0, 1)
        pbr.inputs["Specular IOR Level"].default_value = 0
    tree.links.new(pbr.outputs[0], output.inputs["Surface"])
    keep = {"Emission Color" if n == "emission" else n for n in program.textured}
    for pin in pbr.inputs:
        if not pin.is_linked or pin.name in keep:
            continue
        for link in list(pin.links):
            tree.links.remove(link)
        if pin.name in program.fixed:
            pin.default_value = program.fixed[pin.name]
        elif PROGRAM_INPUTS.get(pin.name) in program.values and not is_text(program.values[PROGRAM_INPUTS[pin.name]]):
            value = program.values[PROGRAM_INPUTS[pin.name]]
            pin.default_value = (*components(value), 1) if pin.type == "RGBA" else value
    if "emission" in program.textured:
        pbr.inputs["Emission Strength"].default_value = 1.0
    elif "emission" in names:
        pbr.inputs["Emission Strength"].default_value = 0.0
    else:
        pbr.inputs["Emission Color"].default_value = (*components(program.values["emission"]), 1)
        pbr.inputs["Emission Strength"].default_value = 1.0
    if source:
        mat["jolteon_shader"] = source


def world_uses(world, kinds):
    return bool(world and world.node_tree and any(n.type in kinds for n in world.node_tree.nodes))


def bake_world(world, path, width=1024):
    """Render a procedural world into an equirectangular EXR laid out like Blender's own maps."""
    from mathutils import Euler
    window = bpy.context.window
    previous = window.scene
    stage = bpy.data.scenes.new("Jolteon World Bake")
    data = bpy.data.cameras.new("Jolteon World Bake")
    camera = bpy.data.objects.new("Jolteon World Bake", data)
    try:
        stage.world = world
        stage.collection.objects.link(camera)
        stage.camera = camera
        data.type = "PANO"
        data.panorama_type = "EQUIRECTANGULAR"
        camera.rotation_euler = Euler((math.pi / 2, 0, -math.pi / 2))
        render = stage.render
        render.engine = "CYCLES"
        stage.cycles.device = "CPU"
        stage.cycles.samples = 4
        stage.cycles.use_denoising = False
        stage.cycles.use_adaptive_sampling = False
        render.resolution_x, render.resolution_y, render.resolution_percentage = width, width // 2, 100
        render.use_compositing = False
        settings = render.image_settings
        settings.file_format, settings.color_mode, settings.color_depth = "OPEN_EXR", "RGB", "16"
        settings.exr_codec = "ZIP"
        render.filepath = str(path)
        window.scene = stage
        bpy.ops.render.render(write_still=True, scene=stage.name)
    finally:
        window.scene = previous
        bpy.data.scenes.remove(stage)
        bpy.data.objects.remove(camera)
        bpy.data.cameras.remove(data)
