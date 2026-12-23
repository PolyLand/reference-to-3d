"""Render clay, visible linework, or a controlled normals comparison with reusable Blender cameras."""
import argparse
import json
import math
import re
import sys
from itertools import product
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

UP = Vector((0, 0, 1))
FRONTS = {"-Y": (0, -1, 0), "+Y": (0, 1, 0), "+X": (1, 0, 0), "-X": (-1, 0, 0)}
SURFACES = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
OPTICS = ("type", "lens", "sensor_fit", "sensor_width", "sensor_height",
          "shift_x", "shift_y", "ortho_scale", "clip_start", "clip_end")


def shader_node(tree, kind):
    # Default node names can be translated by Blender's interface language.
    return next(node for node in tree.nodes if node.type == kind)


def scope_members(args, scene):
    if args.root:
        root = scene.objects.get(args.root)
        if root is None:
            raise ValueError(f"Root is absent from the current scene: {args.root}")
        return {root, *root.children_recursive}
    if args.collection:
        coll = scene.collection if args.collection == scene.collection.name else bpy.data.collections.get(args.collection)
        if coll is None:
            raise ValueError(f"Unknown collection: {args.collection}")
        return set(coll.all_objects)
    return None


def visible_owners(layer):
    if layer.exclude or layer.collection.hide_render or layer.collection.hide_viewport:
        return set()
    members = set(layer.collection.objects)
    for child in layer.children:
        members.update(visible_owners(child))
    return members


def snapshots(members, clay):
    view = bpy.context.view_layer
    visible = visible_owners(view.layer_collection)
    graph = bpy.context.evaluated_depsgraph_get()
    cache = {}
    pieces, corners = [], []
    for item in graph.object_instances:
        obj = item.object
        owner = item.parent.original if item.is_instance and item.parent else obj.original
        if obj.type not in SURFACES or not item.show_self or obj.original.hide_render:
            continue
        if owner not in visible or owner.hide_render or not owner.visible_get(view_layer=view):
            continue
        if members is not None and owner not in members:
            continue
        # Blender can expose a curve's tessellation a second time as a virtual self-instance.
        if item.is_instance and owner == obj.original and obj.type == "MESH" and obj.original.type != "MESH":
            continue
        transform = item.matrix_world.copy()
        # The iterator reuses its object wrapper for instances. Copy while the entry is current.
        key = (obj.original.as_pointer(), obj.type, obj.data.as_pointer())
        if key not in cache:
            mesh = bpy.data.meshes.new_from_object(obj, depsgraph=graph)
            if mesh is None or not mesh.polygons:
                continue
            mesh.materials.clear()
            mesh.materials.append(clay)
            mesh.validate_material_indices()
            xyz = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", xyz)
            xyz = xyz.reshape(-1, 3)
            local = [Vector(p) for p in product(*zip(xyz.min(axis=0), xyz.max(axis=0)))]
            cache[key] = (mesh, local)
        mesh, local = cache[key]
        pieces.append((mesh, transform))
        corners.extend(tuple(transform @ v) for v in local)
    if not pieces:
        raise ValueError("No visible polygon surfaces in the requested scope and view layer")
    return pieces, np.asarray(corners)


def dimensions(value):
    match = re.fullmatch(r"([1-9]\d*)[xX]([1-9]\d*)", value)
    if not match:
        raise argparse.ArgumentTypeError("use WIDTHxHEIGHT in pixels")
    size = [int(n) for n in match.groups()]
    limits = bpy.types.RenderSettings.bl_rna.properties["resolution_x"]
    if any(v < limits.hard_min or v > limits.hard_max for v in size):
        raise argparse.ArgumentTypeError(f"Blender supports sizes in [{limits.hard_min}, {limits.hard_max}]")
    return size


def standard_views(names, forward, points, size):
    front = Vector(FRONTS[forward])
    left = UP.cross(front)
    directions = {
        "front": front, "rear": -front, "left": left, "right": -left, "top": UP,
        "front-left": front + .72 * left + .38 * UP, "front-right": front - .72 * left + .38 * UP,
    }
    plans, widths = [], []
    for name in names:
        if name not in directions:
            raise ValueError(f"Unknown view {name!r}. Choices: {', '.join(directions)}")
        near = directions[name].normalized()
        up_hint = -front if name == "top" else UP
        right = up_hint.cross(near).normalized()
        up = near.cross(right)
        basis = Matrix((right, up, near)).transposed()
        projected = points @ np.array(basis)
        lo, hi = projected.min(axis=0), projected.max(axis=0)
        widths.append(max(hi[0] - lo[0], (hi[1] - lo[1]) * size[0] / size[1]))
        centre = basis @ Vector((lo + hi) * .5)
        plans.append((name, basis, centre, near))
    width = max(widths) * 1.16
    distance = max(width, float(np.linalg.norm(np.ptp(points, axis=0)))) * 2
    if distance <= 1e-8:
        raise ValueError("Degenerate subject extent")
    views = []
    for name, basis, centre, near in plans:
        world = basis.to_4x4()
        world.translation = centre + near * distance
        views.append(dict(name=name, matrix=[list(row) for row in world],
                          optics=dict(type="ORTHO", sensor_fit="HORIZONTAL", ortho_scale=width,
                                      clip_start=distance / 10000, clip_end=distance * 3)))
    return views


def authored_views(names, scene):
    if scene.render.use_border:
        raise ValueError("Cropped border renders need the original shot pipeline or a full-frame camera")
    views = []
    graph = bpy.context.evaluated_depsgraph_get()
    for i, name in enumerate(names, 1):
        obj = scene.objects.get(name)
        if not obj or obj.type != "CAMERA":
            raise ValueError(f"Camera is absent from the current scene: {name}")
        camera = obj.evaluated_get(graph)
        if camera.data.type not in ("PERSP", "ORTHO"):
            raise ValueError("Use the native shot pipeline for non-pinhole or panoramic cameras")
        world = camera.matrix_world.normalized()
        views.append(dict(name=f"camera-{i:02}", source_camera=name, matrix=[list(row) for row in world],
                          optics={key: getattr(camera.data, key) for key in OPTICS}))
    return views


def camera_plan(args, scene, points):
    if args.reuse:
        if args.size or args.front:
            raise ValueError("--reuse takes its size and orientation from the saved manifest")
        if args.reuse.resolve() == (args.out / "cameras.json").resolve():
            raise ValueError("Use a separate output folder when reusing a camera manifest")
        previous = json.loads(args.reuse.read_text(encoding="utf-8"))
        if previous.get("format_version") != 1:
            raise ValueError("Unrecognized camera manifest")
        return {key: previous[key] for key in ("size", "pixel_aspect", "stage", "views")}
    lower, upper = points.min(axis=0), points.max(axis=0)
    stage = dict(centre=((lower + upper) * .5).tolist(), radius=float(np.linalg.norm(upper - lower) * .5))
    if args.camera:
        if args.size or args.front:
            raise ValueError("Named cameras use the scene's original orientation, resolution and pixel aspect")
        render = scene.render
        size = [max(1, int(v * render.resolution_percentage / 100)) for v in (render.resolution_x, render.resolution_y)]
        views = authored_views(args.camera, scene)
        aspect = [render.pixel_aspect_x, render.pixel_aspect_y]
    else:
        size = args.size or [960, 800]
        names = list(dict.fromkeys(n.strip() for n in (args.views or "front,left,front-left").split(",")))
        views = standard_views(names, args.front or "-Y", points, size)
        aspect = [1, 1]
    return dict(size=size, pixel_aspect=aspect, stage=stage, views=views)


def studio(pieces, plan, samples):
    scene = bpy.data.scenes.new("Clay inspection")
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = plan["size"]
    scene.render.pixel_aspect_x, scene.render.pixel_aspect_y = plan["pixel_aspect"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    world = bpy.data.worlds.new("Clay studio world")
    world.use_nodes = True
    background = shader_node(world.node_tree, "BACKGROUND")
    background.inputs["Strength"].default_value = .34
    background.inputs["Color"].default_value = (.75, .75, .75, 1)
    scene.world = world

    def link(label, data):
        obj = bpy.data.objects.new(label, data)
        scene.collection.objects.link(obj)
        return obj

    # Using a parent inverse retains shear from nested non-uniform scales.
    anchor = link("Snapshot placements", None)
    for mesh, transform in pieces:
        obj = link(mesh.name, mesh)
        obj.parent = anchor
        obj.matrix_parent_inverse = transform
    camera = link("Inspection camera", bpy.data.cameras.new("Inspection optics"))
    scene.camera = camera
    lamps = []
    radius = plan["stage"]["radius"]
    for label, offset, power, width in (
        ("Key", (-1.5, 2, 2.4), 185, 1.55),
        ("Fill", (2, .55, 1.2), 72, 1.9),
        ("Rim", (.6, 1.65, -1.8), 155, 1.25),
    ):
        data = bpy.data.lights.new(label, "AREA")
        data.energy = power * radius ** 2
        data.shape = "DISK"
        data.size = width * radius
        lamps.append((link(label, data), Vector(offset) * radius))
    return scene, camera, lamps


def visible_linework(scene, material, crease_degrees):
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.render.dither_intensity = 0
    scene.cycles.use_denoising = False
    background = shader_node(scene.world.node_tree, "BACKGROUND")
    background.inputs["Color"].default_value = (1, 1, 1, 1)
    background.inputs["Strength"].default_value = 1
    tree = material.node_tree
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (1, 1, 1, 1)
    tree.links.new(emission.outputs[0], shader_node(tree, "OUTPUT_MATERIAL").inputs["Surface"])
    scene.render.use_freestyle = True
    freestyle = scene.view_layers[0].freestyle_settings
    freestyle.crease_angle = math.radians(crease_degrees)
    lines = freestyle.linesets[0] if freestyle.linesets else freestyle.linesets.new("Visible edges")
    if not lines.linestyle:
        lines.linestyle = bpy.data.linestyles.new("Inspection ink")
    lines.select_by_visibility = True
    lines.visibility = "VISIBLE"
    lines.select_by_edge_types = True
    for edge in ("silhouette", "border", "crease", "contour", "external_contour"):
        setattr(lines, "select_" + edge, True)
    lines.linestyle.color = (0, 0, 0)
    lines.linestyle.thickness = 1
    scene.render.line_thickness_mode = "ABSOLUTE"
    scene.render.line_thickness = 1


def strip_lighting(scene, shader, key, radius):
    shader.inputs["Roughness"].default_value = .2
    shader_node(scene.world.node_tree, "BACKGROUND").inputs["Strength"].default_value = .16
    key.shape = "RECTANGLE"
    key.size, key.size_y = .27 * radius, 3.1 * radius
    # Both passes take the same number of samples at every pixel, including the silhouette.
    scene.cycles.use_adaptive_sampling = False


def flat_snapshots(pieces):
    for mesh in {mesh for mesh, transform in pieces}:
        custom = mesh.attributes.get("custom_normal")
        if custom is not None:
            mesh.attributes.remove(custom)
        mesh.polygons.foreach_set("use_smooth", np.zeros(len(mesh.polygons), dtype=bool))
        mesh.update()


def render_views(scene, camera, lamps, plan, out, suffix):
    centre = Vector(plan["stage"]["centre"])
    for view in plan["views"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", view["name"]):
            raise ValueError("Invalid output view name in camera manifest")
        camera.matrix_world = Matrix(view["matrix"])
        for key, value in view["optics"].items():
            if key not in OPTICS:
                raise ValueError(f"Unsupported camera property {key}")
            setattr(camera.data, key, value)
        rotation = camera.matrix_world.to_quaternion()
        for lamp, offset in lamps:
            lamp.location = centre + rotation @ offset
            lamp.rotation_euler = (centre - lamp.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out.resolve() / (view["name"] + suffix + ".png"))
        bpy.ops.render.render(scene=scene.name, write_still=True)


def run(args):
    source = bpy.context.scene
    if args.frame is not None:
        whole = math.floor(args.frame)
        source.frame_set(whole, subframe=args.frame - whole)
    mat = bpy.data.materials.new("Inspection neutral")
    mat.use_nodes = True
    bsdf = shader_node(mat.node_tree, "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (.32, .32, .32, 1)
    bsdf.inputs["Roughness"].default_value = .55
    pieces, points = snapshots(scope_members(args, source), mat)
    plan = camera_plan(args, source, points)
    scene, camera, lamps = studio(pieces, plan, args.samples)
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if args.mode == "lines":
        visible_linework(scene, mat, args.crease_angle)
        suffix = "-lines"
    elif args.mode == "normals":
        strip_lighting(scene, bsdf, lamps[0][0].data, plan["stage"]["radius"])
        suffix = "-native"
    render_views(scene, camera, lamps, plan, args.out, suffix)
    if args.mode == "normals":
        flat_snapshots(pieces)
        render_views(scene, camera, lamps, plan, args.out, "-flat")
    manifest = dict(format_version=1, source_file=bpy.data.filepath, source_frame=source.frame_current + source.frame_subframe,
                    scope=args.root or args.collection or "visible scene", surface_instances=len(pieces),
                    mode=args.mode, samples=args.samples, **plan)
    if args.mode == "lines":
        manifest["crease_angle_degrees"] = args.crease_angle
    (args.out / "cameras.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    scope = cli.add_mutually_exclusive_group(required=True)
    scope.add_argument("--root", help="Object and its descendants")
    scope.add_argument("--collection", help="Collection and nested collections")
    scope.add_argument("--all-visible", action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--views", help="Comma-separated inspection views")
    mode.add_argument("--camera", action="append", help="Use a named scene camera; repeat to add another")
    mode.add_argument("--reuse", type=Path, help="Use the camera manifest from a previous inspection")
    cli.add_argument("--front", choices=tuple(FRONTS), help="Asset's forward axis in a Z-up scene; e.g. --front=-Y")
    cli.add_argument("--size", type=dimensions, help="Inspection width and height, e.g. 960x800")
    cli.add_argument("--frame", type=float)
    cli.add_argument("--samples", type=int, default=16)
    cli.add_argument("--mode", choices=("clay", "lines", "normals"), default="clay",
                     help="Neutral clay, visible Freestyle edges, or paired native and flat shading under a strip light")
    cli.add_argument("--crease-angle", type=float, help="Freestyle crease angle in degrees, for --mode lines (default 135)")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if args.samples < 1:
        cli.error("samples must be positive")
    if args.crease_angle is not None and (args.mode != "lines" or not 0 <= args.crease_angle <= 180):
        cli.error("--crease-angle requires --mode lines and a value in [0, 180]")
    if args.mode == "lines" and args.crease_angle is None:
        args.crease_angle = 135.0
    run(args)
