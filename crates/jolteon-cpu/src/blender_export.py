"""Run inside a background Blender process on an unsaved working copy of the scene.
`blender_shader.py` precedes this file in the script handed to Blender."""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


SCENE = bpy.context.scene
BAKE_SIZE = 512
BAKE_INPUTS = {"Base Color", "Roughness", "Metallic", "Emission Color"}


def connected(socket):
    return socket.links[0].from_node if socket and socket.is_linked else None


def output_surface(mat):
    tree = mat.node_tree
    if not tree:
        return None, None
    output = tree.get_output_node("CYCLES") or tree.get_output_node("ALL")
    if not output:
        raise ValueError(f"{mat.name}: missing active Material Output")
    volume = connected(output.inputs.get("Volume"))
    if volume and volume.type != "VOLUME_ABSORPTION":
        raise ValueError(f"{mat.name}: unsupported volume closure {volume.name}")
    root = connected(output.inputs["Surface"])
    if not root:
        raise ValueError(f"{mat.name}: active Material Output has no Surface")
    return output, root


def socket_value(pin):
    if pin.is_linked:
        source = pin.links[0].from_socket
        if source.node.type == "REROUTE":
            return socket_value(source.node.inputs[0])
        if (source.node.type == "BLACKBODY" and not source.node.inputs[0].is_linked
                and "temperature_color" in bpy.types.Light.bl_rna.properties):
            # Blender's light temperature uses the same scene-linear blackbody conversion.
            probe = bpy.data.lights.new("Jolteon blackbody", "POINT")
            try:
                probe.use_temperature = True
                probe.temperature = source.node.inputs[0].default_value
                return (*probe.temperature_color, 1.0)
            finally:
                bpy.data.lights.remove(probe)
        if source.node.type in {"RGB", "VALUE"}:
            return tuple(source.default_value) if source.type == "RGBA" else source.default_value
        return source
    value = pin.default_value
    return tuple(value) if hasattr(value, "__len__") else value


def assign(tree, value, pin):
    if isinstance(value, bpy.types.NodeSocket):
        tree.links.new(value, pin)
    elif pin.type == "RGBA" and isinstance(value, (float, int)):
        pin.default_value = (value, value, value, 1)
    else:
        pin.default_value = value


# Translate legacy lobes into the channels of a single metallic-roughness surface.
# A group keeps its original input bindings and internal texture coordinate network.
DEFAULTS = {"Base Color": (0.0, 0.0, 0.0, 1), "Metallic": 0.0, "Roughness": 0.5,
            "Transmission Weight": 0.0, "IOR": 1.5, "Alpha": 1.0,
            "Emission Color": (0.0, 0.0, 0.0, 1), "Emission Strength": 1.0,
            "Specular IOR Level": 0.0, "Sheen Weight": 0.0, "Sheen Tint": (1, 1, 1, 1), "Sheen Roughness": 0.5}


def blend_value(tree, factor, a, b):
    if a == b or factor == 0:
        return a
    if factor == 1:
        return b
    if not any(isinstance(v, bpy.types.NodeSocket) for v in (factor, a, b)):
        if isinstance(a, tuple):
            return tuple(x * (1 - factor) + y * factor for x, y in zip(a, b))
        return a * (1 - factor) + b * factor
    mix = tree.nodes.new("ShaderNodeMixRGB")
    for pin, value in zip(mix.inputs, (factor, a, b)):
        assign(tree, value, pin)
    return mix.outputs[0]


def closure_channels(tree, socket):
    if not socket.is_linked:
        return {"Alpha": 0.0}
    source = socket.links[0].from_socket
    node = source.node
    if source.type != "SHADER":
        return {"Emission Color": source}
    if node.type == "REROUTE":
        return closure_channels(tree, node.inputs[0])
    if node.type == "GROUP":
        identifier = source.identifier
        node.node_tree = node.node_tree.copy()
        group = node.node_tree
        output = next(n for n in group.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output)
        params = closure_channels(group, next(i for i in output.inputs if i.identifier == identifier))
        for name, value in list(params.items()):
            if isinstance(value, bpy.types.NodeSocket) and value.node.type == "GROUP_INPUT":
                external = next(i for i in node.inputs if i.identifier == value.identifier)
                params[name] = socket_value(external)
            elif isinstance(value, bpy.types.NodeSocket):
                kind = {"RGBA": "NodeSocketColor", "VECTOR": "NodeSocketVector"}.get(value.type, "NodeSocketFloat")
                item = group.interface.new_socket(name="Jolteon " + name, in_out="OUTPUT", socket_type=kind)
                group.links.new(value, next(i for i in output.inputs if i.identifier == item.identifier))
                params[name] = next(i for i in node.outputs if i.identifier == item.identifier)
        return params
    if node.type in {"ADD_SHADER", "MIX_SHADER"}:
        left, right = [closure_channels(tree, pin) for pin in node.inputs if pin.type == "SHADER"]
        factor = 0.5 if node.type == "ADD_SHADER" else socket_value(node.inputs[0])
        # Fresnel mixing of a diffuse layer and glossy coat maps to a dielectric interface.
        if isinstance(factor, bpy.types.NodeSocket) and factor.node.type in {"FRESNEL", "LAYER_WEIGHT"}:
            if left.get("Metallic") == 1.0 or right.get("Metallic") == 1.0:
                # Fac=0 is the facing layer for Fresnel, including a tinted metallic base.
                base, coat = (left, right) if right.get("Metallic") == 1.0 else (right, left)
                return dict(base, **{"Coat Weight": 1.0, "Coat Roughness": coat.get("Roughness", 0.0)})
        if (isinstance(factor, bpy.types.NodeSocket) and factor.node.type == "NEW_GEOMETRY"
                and factor.name == "Backfacing" and left == {"Alpha": 0.0}):
            # A one-sided light portal is transparent when seen from its front.
            return left
        if left == {"Alpha": 0.0} or right == {"Alpha": 0.0}:
            surface = right if left == {"Alpha": 0.0} else left
            return dict(surface, Alpha=blend_value(tree, factor, left.get("Alpha", 1.0), right.get("Alpha", 1.0)))
        # Keep a glossy + velvet mixture reflective, with a separately tinted sheen.
        # The glossy tint carries its mixing weight because metallic has no lobe-weight socket.
        if isinstance(factor, (float, int)):
            for glossy, velvet, weight in ((left, right, factor), (right, left, 1 - factor)):
                if glossy.get("Metallic") == 1 and velvet.get("Sheen Weight") == 1:
                    return dict(glossy, **{"Base Color": blend_value(tree, weight, glossy["Base Color"], (0, 0, 0, 1)),
                                           "Sheen Tint": velvet["Sheen Tint"], "Sheen Weight": weight,
                                           "Sheen Roughness": velvet["Sheen Roughness"]})
        values = {}
        for name in left.keys() | right.keys():
            if name == "Normal":
                values[name] = left.get(name, right.get(name))
            else:
                default = DEFAULTS.get(name, 0.0)
                values[name] = blend_value(tree, factor, left.get(name, default), right.get(name, default))
        return values
    if node.type == "BSDF_PRINCIPLED":
        return {pin.name: socket_value(pin) for pin in node.inputs
                if pin.enabled and (pin.name in DEFAULTS or pin.is_linked or
                                    (pin.type == "VALUE" and pin.name.endswith("Weight") and pin.default_value))}
    if node.type == "EMISSION":
        return {"Emission Color": socket_value(node.inputs["Color"]),
                "Emission Strength": socket_value(node.inputs["Strength"])}
    if node.type == "BSDF_TRANSPARENT":
        return {"Alpha": 0.0}
    if node.type not in {"BSDF_GLASS", "BSDF_DIFFUSE", "BSDF_GLOSSY", "BSDF_TRANSLUCENT", "BSDF_SHEEN"}:
        raise ValueError(f"unsupported surface closure {node.name} ({node.type})")
    values = {"Base Color": socket_value(node.inputs["Color"])}
    if node.inputs.get("Roughness"):
        values["Roughness"] = socket_value(node.inputs["Roughness"])
    if node.inputs.get("Normal") and node.inputs["Normal"].is_linked:
        values["Normal"] = socket_value(node.inputs["Normal"])
    if node.type == "BSDF_GLOSSY":
        values["Metallic"] = 1.0
    elif node.type == "BSDF_GLASS":
        values.update({"IOR": socket_value(node.inputs["IOR"]), "Transmission Weight": 1.0,
                       "Specular IOR Level": 0.5})
    elif node.type == "BSDF_SHEEN":
        # A standalone velvet closure has no Lambertian base.
        values["Sheen Tint"] = values["Base Color"]
        values["Sheen Roughness"] = values["Roughness"]
        values["Sheen Weight"] = 1.0
        values["Base Color"] = (0, 0, 0, 1)
    elif node.type == "BSDF_TRANSLUCENT":
        values["Subsurface Weight"] = 1.0
    return values


def principled_surface(mat):
    output, node = output_surface(mat)
    if node is None:
        return None
    tree = mat.node_tree
    if node.type == "BSDF_PRINCIPLED":
        pbr = node
    else:
        if node.type == "EMISSION":
            tint = connected(node.inputs["Color"])
            mat["jolteon_uniform_emitter"] = (not node.inputs["Strength"].is_linked and
                (tint is None or (tint.type in {"RGB", "BLACKBODY"} and not any(i.is_linked for i in tint.inputs))))
        params = closure_channels(tree, output.inputs["Surface"])
        lobes = [node] if node.type != "MIX_SHADER" else [connected(pin) for pin in node.inputs[1:3]]
        if len(lobes) == 2 and {n.type for n in lobes if n} == {"BSDF_DIFFUSE", "BSDF_GLOSSY"}:
            glossy_index = next(i for i, n in enumerate(lobes) if n.type == "BSDF_GLOSSY")
            glossy, diffuse = lobes[glossy_index], lobes[1 - glossy_index]
            weight = socket_value(node.inputs[0])
            tint = socket_value(glossy.inputs["Color"])
            if (isinstance(weight, (int, float)) and isinstance(tint, tuple)
                    and socket_value(diffuse.inputs["Normal"]) == socket_value(glossy.inputs["Normal"])):
                # Mix closures after evaluation. Interpolating the input colors and
                # roughness first brightens the diffuse base and sharpens the highlight.
                params = closure_channels(tree, node.inputs[2 - glossy_index])
                params["Metallic"] = weight if glossy_index else 1.0 - weight
                params["Roughness"] = socket_value(glossy.inputs["Roughness"])
                mat["jolteon_mixed_glossy_color"] = tint[:3]
        if all(n and n.type in {"BSDF_GLOSSY", "BSDF_SHEEN"} for n in lobes):
            if any(n.type == "BSDF_GLOSSY" for n in lobes):
                mat["jolteon_glossy_tint"] = True
            velvet = next((n for n in lobes if n.type == "BSDF_SHEEN" and n.distribution == "ASHIKHMIN"), None)
            if velvet and isinstance(params.get("Sheen Weight"), (float, int)):
                mat["jolteon_velvet_weight"] = params["Sheen Weight"]
                tint = socket_value(velvet.inputs["Color"])
                if isinstance(tint, tuple):
                    mat["jolteon_velvet_color"] = tint[:3]
        pbr = tree.nodes.new("ShaderNodeBsdfPrincipled")
        for key, value in (DEFAULTS | params).items():
            assign(tree, value, pbr.inputs[key])
        tree.links.new(pbr.outputs[0], output.inputs["Surface"])
        if node.type == "BSDF_GLASS":
            color = params["Base Color"]
            if isinstance(color, tuple):
                mat["jolteon_transmission_color"] = color[:3]
            else:
                mat["jolteon_shader"] = "trans_color=base;" + mat.get("jolteon_shader", "")
    displacement = connected(output.inputs["Displacement"])
    if displacement:
        if displacement.type != "DISPLACEMENT":
            raise ValueError(f"{mat.name}: unsupported displacement {displacement.name}")
        bump = tree.nodes.new("ShaderNodeBump")
        assign(tree, socket_value(displacement.inputs["Height"]), bump.inputs["Height"])
        assign(tree, socket_value(displacement.inputs["Scale"]), bump.inputs["Distance"])
        if pbr.inputs["Normal"].is_linked:
            assign(tree, socket_value(pbr.inputs["Normal"]), bump.inputs["Normal"])
        tree.links.new(bump.outputs[0], pbr.inputs["Normal"])
        tree.links.remove(output.inputs["Displacement"].links[0])
    return pbr


def standard_texture(socket):
    """Image and ORM channels already understood by Blender's glTF exporter."""
    link = socket.links[0]
    node = link.from_node
    if node.type in {"SEPARATE_COLOR", "SEPRGB"}:
        node = connected(node.inputs[0])
    if not node or node.type != "TEX_IMAGE" or node.projection != "FLAT":
        return False
    vector = node.inputs["Vector"]
    if connected(vector) and connected(vector).type == "MAPPING":
        vector = connected(vector).inputs["Vector"]
    return (not vector.is_linked or connected(vector).type == "UVMAP" or
            (connected(vector).type == "TEX_COORD" and vector.links[0].from_socket.name == "UV"))


def check_bake_source(mat, socket, seen):
    """Camera- and ray-dependent values cannot be stored as UV textures."""
    for link in socket.links:
        node = link.from_node
        if node in seen:
            continue
        seen.add(node)
        if (node.type in {"LAYER_WEIGHT", "FRESNEL", "LIGHT_PATH", "SCRIPT", "CAMERA", "SHADER_TO_RGB"}
                or (node.type == "TEX_COORD" and link.from_socket.name in {"Reflection", "Camera", "Window"})
                or (node.type == "NEW_GEOMETRY" and link.from_socket.name in {"Incoming", "Backfacing"})):
            raise ValueError(f"{mat.name}: view-dependent node '{node.name}' cannot be baked to a surface texture")
        if node.type == "GROUP" and node.node_tree:
            for out in node.node_tree.nodes:
                if out.type == "GROUP_OUTPUT" and out.is_active_output:
                    target = next((s for s in out.inputs if s.identifier == link.from_socket.identifier), None)
                    if target:
                        check_bake_source(mat, target, seen)
        for pin in node.inputs:
            check_bake_source(mat, pin, seen)


def surface_plan(mat):
    """Bake list of a material; graphs that cannot be baked become a surface program."""
    trial = mat.copy()
    try:
        material_plan(trial)
    except ValueError as error:
        try:
            program = SurfaceProgram(mat)
            names = program.driven()
            apply_program(mat, program, names, program.source_text(names))
        except Unsupported as reason:
            raise ValueError(f"{error}; as a surface program: {reason}") from error
        return []
    finally:
        bpy.data.materials.remove(trial)
    return material_plan(mat)


def material_plan(mat):
    pbr = principled_surface(mat)
    if pbr is None:
        return []
    scale = pbr.inputs.get("Transmission Dispersion Scale")
    abbe = pbr.inputs.get("Transmission Dispersion Abbe Number")
    if scale and abbe and scale.default_value > 0:
        mat["jolteon_dispersion"] = 20 * scale.default_value / max(abbe.default_value, 1e-5)
    elif "jolteon_dispersion" not in mat:
        for node in mat.node_tree.nodes:
            if node.type == "GROUP" and node.node_tree and node.node_tree.name.startswith("glTF Material Output"):
                pin = node.inputs.get("Dispersion")
                if pin and not pin.is_linked:
                    mat["jolteon_dispersion"] = max(0, pin.default_value)
    bake = []
    for pin in pbr.inputs:
        if not pin.is_linked:
            continue
        if pin.name in BAKE_INPUTS:
            if not standard_texture(pin):
                check_bake_source(mat, pin, set())
                bake.append(pin.name)
        elif pin.name == "Coat Normal":
            # Jolteon uses a shared tangent frame for the base and coat layers.
            if not pbr.inputs["Normal"].is_linked:
                mat.node_tree.links.new(pin.links[0].from_socket, pbr.inputs["Normal"])
                if "Normal" not in bake:
                    bake.append("Normal")
        elif pin.name == "Normal":
            normal = connected(pin)
            if normal.type != "NORMAL_MAP" or not normal.inputs["Color"].is_linked or not standard_texture(normal.inputs["Color"]):
                bake.append("Normal")
        elif pin.name == "Alpha":
            if not standard_texture(pin):
                bake.append(pin.name)
        else:
            raise ValueError(f"{mat.name}: linked Principled '{pin.name}' needs a constant or a supported texture input")
    return bake


def activate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)


def bake_input(obj, mat, name, fallback, size, uv_name):
    output, surface = output_surface(mat)
    tree = mat.node_tree
    pin = surface.inputs[name]
    source = pin.links[0].from_socket
    color = name in {"Base Color", "Emission Color"}
    image = bpy.data.images.new(f"{mat.name}_{name}", width=size, height=size, alpha=False)
    image.colorspace_settings.name = "sRGB" if color else "Non-Color"
    target = tree.nodes.new("ShaderNodeTexImage")
    target.image = image
    tree.nodes.active = target
    normal = name == "Normal"
    emission = None
    convert = None
    if not normal:
        emission = tree.nodes.new("ShaderNodeEmission")
        if not color:
            convert = tree.nodes.new("ShaderNodeMath")
            convert.operation = "MULTIPLY"
            convert.inputs[1].default_value = 1
            tree.links.new(source, convert.inputs[0])
            source = convert.outputs[0]
        tree.links.new(source, emission.inputs["Color"])
        tree.links.new(emission.outputs[0], output.inputs["Surface"])
    # Other slots must not overwrite their own textures while this slot is baking.
    slots = [(slot, slot.material) for slot in obj.material_slots if slot.material != mat]
    for slot, _ in slots:
        slot.material = fallback
    activate(obj)
    result = bpy.ops.object.bake(type="NORMAL" if normal else "EMIT", normal_space="TANGENT", uv_layer=uv_name, margin=4, use_clear=True, use_selected_to_active=False)
    if "FINISHED" not in result:
        raise RuntimeError(f"could not bake {obj.name}/{mat.name}/{name}")
    for slot, old in slots:
        slot.material = old
    tree.links.new(surface.outputs[0], output.inputs["Surface"])
    if emission:
        tree.nodes.remove(emission)
    if convert:
        tree.nodes.remove(convert)
    result = target.outputs["Color"]
    if normal:
        mapping = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(result, mapping.inputs["Color"])
        result = mapping.outputs["Normal"]
    tree.links.new(result, pin)
    image.pack()


def bake_materials(objects, plans):
    jobs = [(obj, [s.material for s in obj.material_slots]) for obj in objects
            if any(plans.get(s.material) for s in obj.material_slots)]
    if not jobs:
        return
    # Evaluate in the source depsgraph, then bake in a scene containing one mesh.
    # Resyncing an entire production scene for every material input is prohibitively expensive.
    window = bpy.context.window
    stage = bpy.data.scenes.new("Jolteon Material Bake")
    stage.render.engine = "CYCLES"
    stage.cycles.device = "CPU"
    stage.cycles.samples = 1
    scratch = bpy.data.materials.new("Jolteon_Bake_Scratch")
    scratch.use_nodes = True
    target = scratch.node_tree.nodes.new("ShaderNodeTexImage")
    target.image = bpy.data.images.new("Jolteon_Scratch", width=16, height=16)
    scratch.node_tree.nodes.active = target
    depsgraph = bpy.context.evaluated_depsgraph_get()
    work = []
    for obj, materials in jobs:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
        if mesh is None or not mesh.polygons:
            continue
        size = BAKE_SIZE
        if len(jobs) > 64 and SCENE.camera:
            from bpy_extras.object_utils import world_to_camera_view
            bounds = [world_to_camera_view(SCENE, SCENE.camera, evaluated.matrix_world @ Vector(c))
                      for c in evaluated.bound_box]
            if all(v.z > 0 for v in bounds):
                span = max(max(v.x for v in bounds) - min(v.x for v in bounds),
                           max(v.y for v in bounds) - min(v.y for v in bounds))
                # Reserve one texel per pixel at the authored resolution, capped at BAKE_SIZE.
                texels = max(32, int(span * max(SCENE.render.resolution_x, SCENE.render.resolution_y)))
                size = min(BAKE_SIZE, 1 << (texels - 1).bit_length())
        work.append((obj, mesh, evaluated.matrix_world.copy(), materials, size))
    window.scene = stage
    try:
        for obj, mesh, transform, materials, size in work:
            proxy = bpy.data.objects.new(obj.name + "_bake", mesh)
            stage.collection.objects.link(proxy)
            proxy.matrix_world = transform
            activate(proxy)
            # Preserve the original render UVs for evaluating texture inputs. A dedicated
            # non-overlapping UV set gives each face its own pixels, including tiled UVs.
            original_uv = next((layer.name for layer in mesh.uv_layers if layer.active_render), None)
            bake_uv = mesh.uv_layers.new(name="Jolteon_Bake")
            mesh.uv_layers.active = bake_uv
            uv_name = bake_uv.name
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(island_margin=0.015)
            bpy.ops.object.mode_set(mode="OBJECT")
            if original_uv:
                mesh.uv_layers[original_uv].active_render = True
            copies = {}
            for index, original in enumerate(materials):
                if not original or index >= len(proxy.material_slots):
                    continue
                if original not in copies:
                    surface = output_surface(original)[1]
                    channels = list(plans.get(original, ()))
                    if surface:
                        for name in (*sorted(BAKE_INPUTS), "Normal", "Alpha"):
                            pin = surface.inputs.get(name)
                            if pin and pin.is_linked and name not in channels:
                                channels.append(name)
                    if not channels:
                        continue
                    mat = original.copy()
                    mat["jolteon_material_name"] = original.get("jolteon_material_name", original.name)
                    copies[original] = (mat, channels)
                proxy.material_slots[index].material = copies[original][0]
            for mat, channels in copies.values():
                for name in channels:
                    bake_input(proxy, mat, name, scratch, size, uv_name)
            for layer_name in list(mesh.uv_layers.keys()):
                if layer_name != uv_name:
                    mesh.uv_layers.remove(mesh.uv_layers[layer_name])
            bpy.data.objects.remove(proxy, do_unlink=True)
    finally:
        window.scene = SCENE
    for obj, mesh, transform, materials, _ in work:
        if obj.type == "MESH":
            obj.modifiers.clear()
            obj.data = mesh
            for slot in obj.material_slots:
                slot.link = "DATA"
        else:
            # glTF can only carry the tessellated render geometry of a curve or metaball.
            replacement = bpy.data.objects.new(obj.name + "_surface", mesh)
            for collection in obj.users_collection:
                collection.objects.link(replacement)
            replacement.matrix_world = transform
            replacement.hide_render = obj.hide_render
            obj.hide_render = True
    bpy.data.scenes.remove(stage)


def camera_optics(scene):
    obj = scene.camera
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cam = obj.evaluated_get(depsgraph)
    data = cam.data
    dof = data.dof
    distance = dof.focus_distance
    if dof.focus_object:
        focus = dof.focus_object.evaluated_get(depsgraph)
        point = focus.matrix_world.translation
        bone = getattr(dof, "focus_subtarget", "")
        if bone and focus.pose and focus.pose.bones.get(bone):
            point = focus.matrix_world @ focus.pose.bones[bone].matrix.translation
        forward = cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
        distance = abs((point - cam.matrix_world.translation).dot(forward))
    aspect = (scene.render.resolution_x * scene.render.pixel_aspect_x /
              (scene.render.resolution_y * scene.render.pixel_aspect_y))
    horizontal = data.sensor_fit == "HORIZONTAL" or (data.sensor_fit == "AUTO" and aspect >= 1)
    return {
        "lens_mm": data.lens, "fstop": dof.aperture_fstop if dof.use_dof else 0.0,
        "blades": dof.aperture_blades, "rotation": dof.aperture_rotation, "ratio": dof.aperture_ratio,
        "focus": distance, "shift_x": data.shift_x * (1 if horizontal else 1 / aspect),
        "shift_y": data.shift_y * (aspect if horizontal else 1),
    }


def collection_instances(scene):
    """Gather evaluated collection instances, including sources outside the view layer."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    prototypes = {}
    instances = []
    instancers = set()
    for instance in depsgraph.object_instances:
        if not instance.is_instance or not instance.show_self:
            continue
        parent = instance.parent.original
        obj = instance.object
        if parent.instance_type != "COLLECTION" or parent.hide_render or obj.original.hide_render:
            continue
        if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT", "META", "LIGHT"}:
            continue
        key = (obj.original, obj.data.as_pointer())
        if key not in prototypes:
            data = (obj.data.copy() if obj.type == "LIGHT" else
                    bpy.data.meshes.new_from_object(obj, preserve_all_data_layers=True, depsgraph=depsgraph))
            local = bpy.data.objects.new(obj.original.name + "_instance", data)
            for src, dst in zip(obj.material_slots, local.material_slots):
                dst.material = src.material
            local.visible_shadow = obj.original.visible_shadow
            prototypes[key] = local
        instances.append((prototypes[key], instance.matrix_world.copy()))
        instancers.add(parent)
    for parent in instancers:
        parent.instance_type = "NONE"
    # Bake a prototype once. All occurrences reference its evaluated mesh and material slots.
    pending = []
    seen = set()
    for prototype, matrix in instances:
        if prototype in seen:
            pending.append((prototype, matrix))
        else:
            scene.collection.objects.link(prototype)
            prototype.matrix_world = matrix
            seen.add(prototype)
    return pending


def emissive_rectangle(obj):
    """Identify a uniform mesh emitter that can be sampled exactly as an area light."""
    if obj.type != "MESH" or obj.modifiers or len(obj.data.polygons) != 1:
        return None
    face = obj.data.polygons[0]
    if len(face.vertices) != 4 or face.material_index >= len(obj.material_slots):
        return None
    material = obj.material_slots[face.material_index].material
    if not material or not material.get("jolteon_uniform_emitter"):
        return None
    corners = [obj.matrix_world @ obj.data.vertices[i].co for i in face.vertices]
    x, y = corners[1] - corners[0], corners[3] - corners[0]
    if min(x.length, y.length) < 0.01 or abs(x.normalized().dot(y.normalized())) > 1e-4:
        return None
    if (corners[0] + x + y - corners[2]).length > 1e-4 * max(x.length, y.length):
        return None
    _, node = output_surface(material)
    color = socket_value(node.inputs["Emission Color"])
    if isinstance(color, bpy.types.NodeSocket):
        # The original uniform color (e.g. a Blackbody node) has already been baked.
        if color.node.type != "TEX_IMAGE":
            return None
        image = color.node.image
        uv_data = obj.data.uv_layers.active.data
        uv = sum((uv_data[i].uv for i in face.loop_indices), Vector((0, 0))) / 4
        ix, iy = [min(n - 1, max(0, int(coord * n))) for coord, n in zip(uv, image.size)]
        start = 4 * (iy * image.size[0] + ix)
        color = image.pixels[start:start + 3]
    strength = socket_value(node.inputs["Emission Strength"])
    if not isinstance(strength, (float, int)) or strength <= 0:
        return None
    return {"name": obj.name, "pos": list((corners[0] + corners[2]) / 2), "shape": "EMITTER",
            "dir": list(x.cross(y).normalized()), "up": list(y.normalized()), "width": x.length,
            "height": y.length, "color": list(color[:3]), "power": math.pi * x.length * y.length * strength}


def portal_lights(objects):
    """Integrate a one-sided emission closure over the cosine-weighted outgoing hemisphere."""
    lights, cache = [], {}
    for obj in objects:
        if obj.type != "MESH":
            continue
        for slot in obj.material_slots:
            mat = slot.material
            if not mat or not mat.node_tree:
                continue
            output = mat.node_tree.get_output_node("CYCLES")
            root = connected(output.inputs["Surface"]) if output else None
            if not root or root.type != "MIX_SHADER":
                continue
            factor = socket_value(root.inputs[0])
            clear, emitter = (connected(pin) for pin in root.inputs[1:3])
            if not (isinstance(factor, bpy.types.NodeSocket) and factor.node.type == "NEW_GEOMETRY"
                    and factor.name == "Backfacing" and clear and clear.type == "BSDF_TRANSPARENT"
                    and emitter and emitter.type == "EMISSION"):
                continue
            for face in obj.data.polygons:
                if face.material_index != slot.slot_index or len(face.vertices) != 4:
                    continue
                corners = [obj.matrix_world @ obj.data.vertices[i].co for i in face.vertices]
                x, y = corners[1] - corners[0], corners[3] - corners[0]
                if min(x.length, y.length) < 1e-5 or abs(x.normalized().dot(y.normalized())) > 1e-4:
                    continue
                if (corners[0] + x + y - corners[2]).length > 1e-4 * max(x.length, y.length):
                    continue
                normal = y.cross(x).normalized()
                key = (mat, tuple(round(v, 5) for v in normal))
                if key not in cache:
                    cache[key] = hemispherical_emission(mat, emitter.name, normal)
                color, profile = cache[key]
                lights.append(dict(name=obj.name, pos=list((corners[0] + corners[2]) / 2),
                                   shape="RECTANGLE", dir=list(normal), up=list(y.normalized()),
                                   width=x.length, height=y.length, color=color, profile=profile,
                                   camera_visible=bool(obj.visible_camera),
                                   power=math.pi * x.length * y.length))
    return lights


def hemispherical_emission(material, emitter_name, normal):
    # A float bake preserves radiances above one. Each texel evaluates the source
    # emission graph at a different outgoing direction, including sky and RGB curves.
    window = bpy.context.window
    previous = window.scene
    stage = bpy.data.scenes.new("Jolteon directional emission")
    stage.render.engine = "CYCLES"
    stage.cycles.samples = 1
    window.scene = stage
    try:
        count = 8
        vertices, faces, directions = [], [], []
        axis = Vector((0, 0, 1)) if abs(normal.z) < 0.99 else Vector((1, 0, 0))
        tangent = normal.cross(axis).normalized()
        bitangent = normal.cross(tangent)
        for j in range(count):
            radius = math.sqrt((j + 0.5) / count)
            for i in range(count):
                phi = math.tau * (i + 0.5) / count
                directions.append(tangent * (radius * math.cos(phi)) + bitangent * (radius * math.sin(phi))
                                  + normal * math.sqrt(1 - radius * radius))
                start = len(vertices)
                vertices.extend([(i, j, 0), (i+1, j, 0), (i+1, j+1, 0), (i, j+1, 0)])
                faces.append(tuple(range(start, start + 4)))
        mesh = bpy.data.meshes.new("Hemisphere quadrature")
        mesh.from_pydata(vertices, [], faces)
        proxy = bpy.data.objects.new(mesh.name, mesh)
        stage.collection.objects.link(proxy)
        uv = mesh.uv_layers.new()
        for loop in mesh.loops:
            co = vertices[loop.vertex_index]
            uv.data[loop.index].uv = (co[0] / count, co[1] / count)
        mat = material.copy()
        mesh.materials.append(mat)
        tree = mat.node_tree
        for kind, output, attr_name in [("TEX_COORD", "Reflection", "reflection_dir"),
                                        ("NEW_GEOMETRY", "Incoming", "incoming_dir")]:
            attr = mesh.attributes.new(attr_name, "FLOAT_VECTOR", "FACE")
            for entry, wi in zip(attr.data, directions):
                entry.vector = 2 * normal.dot(wi) * normal - wi if output == "Reflection" else wi
            node = tree.nodes.new("ShaderNodeAttribute")
            node.attribute_name = attr_name
            for source in list(tree.nodes):
                if source.type == kind:
                    for link in list(source.outputs[output].links):
                        tree.links.new(node.outputs["Vector"], link.to_socket)
        tree.links.new(tree.nodes[emitter_name].outputs[0], tree.get_output_node("CYCLES").inputs["Surface"])
        image = bpy.data.images.new("Portal radiance", width=count, height=count, float_buffer=True)
        image.colorspace_settings.name = "Non-Color"
        target = tree.nodes.new("ShaderNodeTexImage")
        target.image = image
        tree.nodes.active = target
        activate(proxy)
        bpy.ops.object.bake(type="EMIT", margin=0, use_selected_to_active=False)
        pixels = image.pixels[:]
        mean = [sum(pixels[c::4]) / (count * count) for c in range(3)]
        return mean, [value for i, value in enumerate(pixels) if i % 4 != 3]
    finally:
        window.scene = previous
        bpy.data.scenes.remove(stage)


SUPPORTED_ENV_EXTS = {".exr", ".hdr", ".pic", ".png", ".jpg", ".jpeg"}


def unreroute_socket(socket):
    while socket and socket.is_linked:
        src = socket.links[0].from_socket
        if src.node.type == "REROUTE":
            socket = src.node.inputs[0]
            continue
        return src.node, src
    return None, None


def exr_directly_supported(raw):
    """True when bytes are a single-part scanline OpenEXR with NONE/RLE/ZIPS/ZIP compression."""
    if len(raw) < 16 or raw[:4] != b"\x76\x2f\x31\x01":
        return False
    flags = int.from_bytes(raw[4:8], "little")
    if flags & (0x200 | 0x800 | 0x1000):  # tiled, deep, or multipart
        return False
    pos = 8
    while pos < len(raw):
        if raw[pos] == 0:
            return False
        n_end = raw.find(b"\x00", pos)
        if n_end < 0:
            return False
        name = raw[pos:n_end]
        pos = n_end + 1
        t_end = raw.find(b"\x00", pos)
        if t_end < 0 or t_end + 5 > len(raw):
            return False
        pos = t_end + 1
        size = int.from_bytes(raw[pos:pos + 4], "little")
        pos += 4
        if pos + size > len(raw):
            return False
        if name == b"compression" and size == 1:
            return raw[pos] in (0, 1, 2, 3)
        pos += size
    return False


def save_world_env_exr(image, dst_path):
    """Transcode an arbitrary Blender image (PIZ/DWAA EXR, packed, generated) to ZIP half-float EXR."""
    stage = bpy.data.scenes.new("Jolteon World Export")
    try:
        img_set = stage.render.image_settings
        img_set.file_format = "OPEN_EXR"
        img_set.color_mode = "RGB"
        img_set.color_depth = "16"
        img_set.exr_codec = "ZIP"
        stage.view_settings.view_transform = "Raw"
        stage.view_settings.look = "None"
        stage.view_settings.exposure = 0.0
        stage.view_settings.gamma = 1.0
        image.save_render(str(dst_path), scene=stage)
    finally:
        bpy.data.scenes.remove(stage)


def extract_background_spec(node):
    """Parse a Blender Background shader node into solid, equirectangular HDRI, or Physical Sky."""
    if node is None or node.type != "BACKGROUND":
        return None
    strength = socket_value(node.inputs["Strength"])
    if not isinstance(strength, (int, float)):
        return None
    strength = max(0.0, float(strength))
    color_pin = node.inputs["Color"]
    src_node, _ = unreroute_socket(color_pin)
    # Unwrap simple scalar value/brightness scaling around an environment or sky texture.
    while src_node and src_node.type == "HUE_SAT":
        hue = socket_value(src_node.inputs["Hue"])
        sat = socket_value(src_node.inputs["Saturation"])
        val = socket_value(src_node.inputs["Value"])
        fac = socket_value(src_node.inputs["Fac"])
        if (isinstance(hue, (int, float)) and abs(hue - 0.5) < 1e-4
                and isinstance(sat, (int, float)) and abs(sat - 1.0) < 1e-4
                and isinstance(fac, (int, float)) and abs(fac - 1.0) < 1e-4
                and isinstance(val, (int, float))):
            strength *= max(0.0, float(val))
            color_pin = src_node.inputs["Color"]
            src_node, _ = unreroute_socket(color_pin)
        else:
            break
    if src_node and src_node.type == "TEX_ENVIRONMENT":
        if src_node.image is None or src_node.projection != "EQUIRECTANGULAR":
            return None
        rot_deg = 0.0
        vec_node, _ = unreroute_socket(src_node.inputs.get("Vector"))
        if vec_node and vec_node.type == "MAPPING":
            rot = vec_node.inputs.get("Rotation")
            if rot and not rot.is_linked:
                rot_z = float(rot.default_value[2])
                sign = -1.0 if vec_node.vector_type == "TEXTURE" else 1.0
                rot_deg = math.degrees(sign * rot_z)
        return ("env", src_node.image, rot_deg, strength)
    if src_node and src_node.type == "TEX_SKY":
        return ("sky", {
            "sun_elevation_deg": math.degrees(float(getattr(src_node, "sun_elevation", 0.5))),
            "sun_azimuth_deg": math.degrees(float(getattr(src_node, "sun_rotation", 0.0))),
            "air_density": float(getattr(src_node, "air_density", 1.0)),
            "dust_density": float(getattr(src_node, "dust_density", 1.0)),
            "ozone_density": float(getattr(src_node, "ozone_density", 1.0)),
            "altitude_m": float(getattr(src_node, "altitude", 0.0)),
        }, strength)
    color = socket_value(color_pin)
    if isinstance(color, tuple):
        return ("solid", tuple(c * strength for c in color[:3]), strength)
    return None


def export_world_volume(scene, output):
    """Export homogeneous world Volume Scatter / Principled Volume / Volume Absorption."""
    if not output:
        return
    vol_pin = output.inputs.get("Volume")
    vol_node, _ = unreroute_socket(vol_pin)
    if not vol_node:
        return
    if vol_node.type == "VOLUME_SCATTER":
        density = socket_value(vol_node.inputs["Density"])
        color = socket_value(vol_node.inputs["Color"])
        aniso = socket_value(vol_node.inputs["Anisotropy"])
        if isinstance(density, (int, float)) and density > 1e-6:
            rgb = list(color[:3]) if isinstance(color, tuple) else [0.85, 0.88, 0.92]
            scene["jolteon_world_volume"] = {
                "density": float(density),
                "color": [max(0.0, min(1.0, float(c))) for c in rgb],
                "anisotropy": float(aniso) if isinstance(aniso, (int, float)) else 0.0,
                "emission": [0.0, 0.0, 0.0],
            }
    elif vol_node.type == "VOLUME_PRINCIPLED":
        density = socket_value(vol_node.inputs["Density"])
        color = socket_value(vol_node.inputs["Color"])
        aniso = socket_value(vol_node.inputs["Anisotropy"])
        em_str = socket_value(vol_node.inputs.get("Emission Strength")) if vol_node.inputs.get("Emission Strength") else 0.0
        em_col = socket_value(vol_node.inputs.get("Emission Color")) if vol_node.inputs.get("Emission Color") else (0.0, 0.0, 0.0, 1.0)
        if isinstance(density, (int, float)) and density > 1e-6:
            rgb = list(color[:3]) if isinstance(color, tuple) else [0.85, 0.88, 0.92]
            es = float(em_str) if isinstance(em_str, (int, float)) else 0.0
            ec = [float(c) * es for c in em_col[:3]] if isinstance(em_col, tuple) else [0.0, 0.0, 0.0]
            scene["jolteon_world_volume"] = {
                "density": float(density),
                "color": [max(0.0, min(1.0, float(c))) for c in rgb],
                "anisotropy": float(aniso) if isinstance(aniso, (int, float)) else 0.0,
                "emission": ec,
            }
    elif vol_node.type == "VOLUME_ABSORPTION":
        density = socket_value(vol_node.inputs["Density"])
        if isinstance(density, (int, float)) and density > 1e-6:
            scene["jolteon_world_volume"] = {
                "density": float(density),
                "color": [0.0, 0.0, 0.0],
                "anisotropy": 0.0,
                "emission": [0.0, 0.0, 0.0],
            }


def export_world_lighting(scene, out_path, external_paths):
    world = scene.world
    spec = None
    bg_ev = 0.0
    if world and world.node_tree:
        output = world.node_tree.get_output_node("CYCLES") or world.node_tree.get_output_node("ALL")
        export_world_volume(scene, output)
        root, _ = unreroute_socket(output.inputs["Surface"]) if output else (None, None)
        if root is None:
            spec = ("solid", (0.0, 0.0, 0.0), 0.0)
        elif root.type == "BACKGROUND":
            spec = extract_background_spec(root)
        elif root.type == "MIX_SHADER":
            fac_node, fac_sock = unreroute_socket(root.inputs[0])
            if fac_node and fac_node.type == "LIGHT_PATH" and fac_sock.name == "Is Camera Ray":
                light_node, _ = unreroute_socket(root.inputs[1])
                cam_node, _ = unreroute_socket(root.inputs[2])
                spec = extract_background_spec(light_node)
                cam_spec = extract_background_spec(cam_node)
                if (spec and spec[0] == "env" and cam_spec and cam_spec[0] == "env"
                        and spec[1] == cam_spec[1] and spec[3] > 0.0 and cam_spec[3] > 0.0):
                    bg_ev = math.log2(cam_spec[3] / spec[3])
    elif scene.camera:
        spec = ("solid", (0.0, 0.0, 0.0) if not world else tuple(world.color), 1.0)

    if spec and spec[0] == "env":
        _, image, rot_deg, strength = spec
        if strength <= 0.0:
            scene["jolteon_world"] = [0.0, 0.0, 0.0]
            return
        meta = {"strength": strength, "rotation_deg": rot_deg, "bg_ev": bg_ev}
        used_external = False
        if image.packed_file is None and image.filepath:
            resolved = Path(bpy.path.abspath(image.filepath, library=image.library)).resolve()
            if resolved.is_file():
                external_paths.add(str(resolved))
                ext = resolved.suffix.lower()
                if ext in SUPPORTED_ENV_EXTS:
                    direct_ok = True
                    if ext == ".exr":
                        with open(resolved, "rb") as fh:
                            direct_ok = exr_directly_supported(fh.read(8192))
                    if direct_ok:
                        meta["path"] = str(resolved)
                        used_external = True
        if not used_external:
            if image.packed_file is not None and len(image.packed_file.data) > 0:
                raw = bytes(image.packed_file.data)
                ext = Path(image.filepath or image.name).suffix.lower()
                direct_ok = ext in SUPPORTED_ENV_EXTS and (ext != ".exr" or exr_directly_supported(raw[:8192]))
                if direct_ok:
                    sidecar = out_path.with_suffix(f".world{ext}")
                    sidecar.write_bytes(raw)
                    meta["sidecar_ext"] = ext
                else:
                    sidecar = out_path.with_suffix(".world.exr")
                    save_world_env_exr(image, sidecar)
                    meta["sidecar_ext"] = ".exr"
            else:
                if not image.has_data or image.size[0] == 0 or image.size[1] == 0:
                    return
                sidecar = out_path.with_suffix(".world.exr")
                save_world_env_exr(image, sidecar)
                meta["sidecar_ext"] = ".exr"
        scene["jolteon_world_env"] = meta
        return

    if spec and spec[0] == "sky":
        _, sky_params, strength = spec
        if strength <= 0.0:
            scene["jolteon_world"] = [0.0, 0.0, 0.0]
        else:
            scene["jolteon_world_sky"] = dict(sky_params, strength=strength)
        return

    if spec is None and scene.camera and world and world.node_tree and not world_uses(world, {"LIGHT_PATH", "TEX_IMAGE"}):
        # Any other camera-independent graph, such as a gradient sky, becomes an equirectangular map.
        bake_world(world, out_path.with_suffix(".world.exr"))
        scene["jolteon_world_env"] = {"strength": 1.0, "rotation_deg": 0.0, "bg_ev": 0.0, "sidecar_ext": ".exr"}
        return

    if scene.camera and spec and spec[0] == "solid":
        scene["jolteon_world"] = list(spec[1])


def area_light(obj, power, color, smooth):
    light, matrix = obj.data, obj.matrix_world
    scale = matrix.to_scale()
    size_y = light.size_y if light.shape in {"RECTANGLE", "ELLIPSE"} else light.size
    rotation = matrix.to_quaternion()
    return {"name": obj.name, "pos": list(matrix.translation), "shape": light.shape,
            "dir": list(rotation @ Vector((0, 0, -1))), "up": list(rotation @ Vector((0, 1, 0))),
            "width": light.size * abs(scale.x), "height": size_y * abs(scale.y),
            "color": color, "power": power, "smooth": smooth,
            "camera_visible": bool(obj.visible_camera), "glossy_visible": bool(obj.visible_glossy)}


def light_emission(obj):
    """(power, colour, falloff smoothing, supported) of a lamp object."""
    light = obj.data
    power = light.energy * 2 ** getattr(light, "exposure", 0)
    if hasattr(light, "normalize") and not light.normalize:
        power *= light.area(matrix_world=obj.matrix_world)
    color = [a * b for a, b in zip(light.color, getattr(light, "temperature_color", (1.0, 1.0, 1.0)))]
    smooth = 0.0
    supported = True
    if light.node_tree:
        output = light.node_tree.get_output_node("CYCLES")
        emission = connected(output.inputs["Surface"]) if output else None
        supported = emission and emission.type == "EMISSION"
        if supported:
            strength = socket_value(emission.inputs["Strength"])
            tint = socket_value(emission.inputs["Color"])
            if (isinstance(strength, bpy.types.NodeSocket) and strength.node.type == "LIGHT_FALLOFF"
                    and strength.name == "Quadratic"):
                falloff = strength.node
                strength = socket_value(falloff.inputs["Strength"])
                smooth = socket_value(falloff.inputs["Smooth"])
            supported = isinstance(strength, (int, float)) and isinstance(smooth, (int, float)) and isinstance(tint, tuple)
            if supported:
                power *= strength
                color = [a * b for a, b in zip(color, tint)]
    return power, color, smooth if supported else 0.0, supported


def scene_lighting(scene, objects, lights, out_path, external_paths, film):
    scene["jolteon_view_transform"] = scene.view_settings.view_transform
    scene["jolteon_exposure_ev"] = scene.view_settings.exposure
    scene["jolteon_cycles"] = dict(max_bounces=scene.cycles.max_bounces,
                                   direct_clamp=scene.cycles.sample_clamp_direct,
                                   indirect_clamp=scene.cycles.sample_clamp_indirect)
    if not film:
        export_world_lighting(scene, out_path, external_paths)
    for obj in objects:
        if not obj.visible_shadow:
            obj["jolteon_visible_shadow"] = False
        if not obj.visible_camera:
            obj["jolteon_visible_camera"] = False
        # Lights sampled in place of a mesh would stay behind when the mesh moves.
        emitter = None if film else emissive_rectangle(obj)
        if emitter:
            if not obj.visible_camera and obj.visible_diffuse and obj.visible_glossy:
                # The analytic rectangle handles secondary hits and direct sampling.
                obj.hide_render = True
                emitter["shape"] = "RECTANGLE"
            lights.append(emitter)
            lights.append(dict(emitter, dir=[-v for v in emitter["dir"]]))
        if obj.type != "LIGHT":
            continue
        light = obj.data
        power, color, smooth, supported = light_emission(obj)
        if light.type != "AREA":
            if light.type == "SUN":
                obj["jolteon_sun_angle"] = math.degrees(light.angle)
            else:
                obj["jolteon_light_radius"] = light.shadow_soft_size
            if supported:
                obj["jolteon_light_power"] = power
                obj["jolteon_light_color"] = color
                obj["jolteon_falloff_smooth"] = smooth
            continue
        lights.append(area_light(obj, power, color, smooth))
    if lights:
        scene["jolteon_area_lights"] = lights


def export(path, programmed=(), film=False):
    # Blender includes its bundled brush library even in a factory-default scene.
    bundled = Path(bpy.utils.system_resource("DATAFILES")).resolve()
    external_paths = {
        str(Path(p).resolve())
        for p in bpy.utils.blend_paths(absolute=True, packed=False)
        if p and not Path(p).resolve().is_relative_to(bundled)
    }
    if SCENE.camera:
        SCENE.camera.data["jolteon_camera"] = camera_optics(SCENE)
    for obj in SCENE.objects:
        if obj.type == "CAMERA" and obj != SCENE.camera:
            obj.hide_render = True
    pending = collection_instances(SCENE)
    objects = [o for o in bpy.context.view_layer.objects if o.visible_get() and not o.hide_render]
    local_materials = {}
    for obj in objects:
        for slot in obj.material_slots:
            mat = slot.material
            if mat and mat.library:
                if mat not in local_materials:
                    local_materials[mat] = mat.copy()
                    local_materials[mat]["jolteon_material_name"] = mat.name
                slot.material = local_materials[mat]
    materials = {slot.material for o in objects for slot in o.material_slots if slot.material}
    lights = [] if film else portal_lights(objects)
    plans = {}
    for mat in sorted(materials, key=lambda m: m.name_full):
        try:
            plans[mat] = [] if mat in programmed else surface_plan(mat)
        except Exception as exc:
            raise ValueError(f"{mat.name}: {type(exc).__name__}: {exc}") from exc
    # glTF stores skinned positions in bind space; the static renderer needs the
    # evaluated pose, including modifiers that follow the armature in the stack.
    depsgraph = bpy.context.evaluated_depsgraph_get()
    posed = [(obj, bpy.data.meshes.new_from_object(obj.evaluated_get(depsgraph),
                  preserve_all_data_layers=True, depsgraph=depsgraph))
             for obj in objects if obj.type == "MESH" and
             any(mod.type == "ARMATURE" for mod in obj.modifiers)]
    for obj, mesh in posed:
        obj.modifiers.clear()
        obj.data = mesh
    bake_materials(objects, plans)
    for prototype, matrix in pending:
        obj = prototype.copy()
        SCENE.collection.objects.link(obj)
        obj.matrix_world = matrix
        if not obj.visible_shadow:
            obj["jolteon_visible_shadow"] = False
        if obj.type == "LIGHT":
            objects.append(obj)
    scene_lighting(SCENE, objects, lights, path, external_paths, film)
    result = bpy.ops.export_scene.gltf(
        filepath=str(path), export_format="GLB", use_active_scene=True, export_extras=True,
        use_visible=True, use_renderable=True, export_apply=True, export_animations=False,
        export_current_frame=True, export_skins=False, export_cameras=True, export_lights=True, export_tangents=True,
        export_image_format="AUTO", export_import_convert_lighting_mode="RAW",
    )
    if "FINISHED" not in result:
        raise RuntimeError("glTF exporter did not finish")
    sorted_deps = sorted(external_paths)
    (path.parent / "deps.txt").write_text(
        "\n".join(sorted_deps) + ("\n" if sorted_deps else ""),
        encoding="utf-8",
    )
