"""Render the frozen USD material orbit and export the metric rest geometry."""
from hashlib import file_digest, sha256
import json
from math import cos, radians, sin
from pathlib import Path
import re

from sandflow_evals.inputs import cycles_render

RECIPE = {
    "blender": "5.0.1",
    "engine": "CYCLES",
    "resolution": 512,
    "samples": 32,
    "cycles_seed": 0,
    "azimuths_deg": [45, 135, 225, 315],
    "elevation_deg": 30,
    "focal_mm": 50,
    "sensor_mm": 36,
    "bbox_margin": 1.15,
    "render_max_extent": 2.0,
    "clay_linear_rgb": [0.62, 0.56, 0.48],
    "surround_linear_rgb": [0.24, 0.24, 0.24],
    "input_materials": "USD Preview Surface via Principled BSDF",
    "gallery_target_material": "clay",
    "world_strength": 0.50,
    "lights": [
        {"azimuth": 315, "elevation": 50, "distance": 6, "power": 900, "size": 4},
        {"azimuth": 75, "elevation": 45, "distance": 6, "power": 480, "size": 5},
        {"azimuth": 195, "elevation": 60, "distance": 6, "power": 600, "size": 4},
    ],
    "color_management": "AgX",
    "target_coordinates": "GLB_Y_UP_METERS",
}
VIEWS = tuple(f"view-{angle}.png" for angle in RECIPE["azimuths_deg"])
TARGET = "target.glb"


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def recipe():
    return RECIPE | {"code_sha256": {
        "render.py": digest(Path(__file__)),
        "cycles_render.py": digest(Path(cycles_render.__file__)),
    }}


def recipe_bytes():
    return (json.dumps(recipe(), sort_keys=True, indent=2) + "\n").encode()


def recipe_digest():
    return sha256(recipe_bytes()).hexdigest()


def read_stage(bpy, path):
    import numpy as np

    with path.open("rb") as stream:
        header = stream.read(16384).split(b"\ndef ", 1)[0]
    meter = re.search(rb"^\s*metersPerUnit\s*=\s*([^\s]+)", header, flags=re.M)
    axis = re.search(rb'^\s*upAxis\s*=\s*"([^"]+)"', header, flags=re.M)
    if not meter or float(meter[1]) != 1 or not axis or axis[1] != b"Z":
        raise ValueError(f"Expected an explicit meter/Z-up stage: {path.name}")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1
    status = bpy.ops.wm.usd_import(
        filepath=str(path), scale=1.0, import_materials=True, import_usd_preview=True, import_cameras=False,
        import_curves=False, import_lights=False, import_volumes=False, import_points=False,
        import_skeletons=False, import_blendshapes=False, read_mesh_uvs=True,
        import_subdivision=False, set_frame_range=False,
    )
    if status != {"FINISHED"}:
        raise ValueError(f"USD import failed: {path.name}")
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    vertices, faces, smooth = [], [], []
    offset = 0
    for instance in depsgraph.object_instances:
        obj = instance.object
        if obj.type != "MESH":
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        if not mesh.loop_triangles:
            continue
        coords = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get("co", coords.ravel())
        transform = np.array(instance.matrix_world)
        vertices.append(coords @ transform[:3, :3].T + transform[:3, 3])
        triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
        if np.linalg.det(transform[:3, :3]) < 0:
            triangles = triangles[:, [0, 2, 1]]
        faces.append(triangles + offset)
        flags = np.empty(len(mesh.loop_triangles), dtype=bool)
        mesh.loop_triangles.foreach_get("use_smooth", flags)
        smooth.append(flags)
        offset += len(coords)
    if not vertices:
        raise ValueError(f"No visible mesh: {path.name}")
    points, triangles = np.concatenate(vertices), np.concatenate(faces)
    # Bound and frame the surface only, even if the USD includes loose vertices.
    used, inverse = np.unique(triangles, return_inverse=True)
    points = points[used].astype(np.float32)
    if not np.isfinite(points).all() or np.ptp(points, axis=0).max() <= 0:
        raise ValueError(f"Invalid mesh extent: {path.name}")
    return points, inverse.reshape(triangles.shape), np.concatenate(smooth)


def imported_materials(bpy):
    materials = {slot.material for obj in bpy.context.scene.objects if obj.type == "MESH"
                 for slot in obj.material_slots if slot.material}
    principals = []
    images = {}
    for mat in sorted(materials, key=lambda material: material.name):
        if not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                color = node.inputs["Base Color"]
                principals.append(dict(material=mat.name, rgba=list(color.default_value),
                                       linked=color.is_linked))
            elif node.type == "TEX_IMAGE":
                img = node.image
                if img is None or not all(img.size):
                    raise ValueError(f"USD texture could not be loaded: {mat.name}")
                images[img.name] = list(img.size)
    if materials and not principals:
        raise ValueError("Bound USD materials did not produce a Principled shader")
    return dict(count=len(materials), principled=principals, texture_sizes=images)


def export_target(path, vertices, faces):
    import numpy as np
    import trimesh

    # Rotate from Blender Z-up to glTF Y-up. Translation and metric scale are preserved.
    y_up = vertices[:, [0, 2, 1]].copy()
    y_up[:, 2] *= -1
    trimesh.Trimesh(vertices=y_up, faces=faces, process=False).export(path)
    replay = trimesh.load_mesh(path, process=False)
    z_up = replay.vertices[:, [0, 2, 1]].copy()
    z_up[:, 1] *= -1
    if not np.array_equal(z_up, vertices) or not np.array_equal(replay.faces, faces):
        raise ValueError("GLB round-trip changed the metric geometry")
    return z_up


def material(bpy, name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (*color, 1)
    shader.inputs["Roughness"].default_value = 1
    shader.inputs["Specular IOR Level"].default_value = 0
    return mat


def direction(azimuth, elevation):
    az, el = radians(azimuth), radians(elevation)
    return cos(el) * cos(az), cos(el) * sin(az), sin(el)


def render(usd, output, *, pilot=False):
    import bpy
    from itertools import product
    from mathutils import Matrix, Vector
    import numpy as np

    if bpy.app.version_string != RECIPE["blender"]:
        raise ValueError(f"Unexpected Blender version: {bpy.app.version_string}")
    vertices, faces, smooth = read_stage(bpy, usd)
    materials = imported_materials(bpy)
    replay = export_target(output / TARGET, vertices, faces)
    lo, hi = vertices.min(0), vertices.max(0)
    shift = np.array([*(lo[:2] + hi[:2]) / 2, lo[2]])
    scale = RECIPE["render_max_extent"] / float(max(hi - lo))

    scene = bpy.context.scene
    imported = list(scene.objects)
    transform = Matrix.Scale(scale, 4) @ Matrix.Translation(-Vector(shift))
    for obj in imported:
        if obj.parent is None:
            obj.matrix_world = transform @ obj.matrix_world
    floor_mat = material(bpy, "Ground", RECIPE["surround_linear_rgb"])
    bpy.ops.mesh.primitive_plane_add(size=200)
    bpy.context.object.data.materials.append(floor_mat)
    world = bpy.data.worlds.new("Solid environment")
    world.use_nodes = True
    scene.world = world
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*RECIPE["surround_linear_rgb"], 1)
    bg.inputs["Strength"].default_value = RECIPE["world_strength"]
    corners = (np.array(list(product(*zip(lo, hi)))) - shift) * scale
    center = Vector((corners.min(0) + corners.max(0)) / 2)
    for spec in RECIPE["lights"]:
        data = bpy.data.lights.new("Softbox", "AREA")
        data.energy, data.size = spec["power"], spec["size"]
        lamp = bpy.data.objects.new("Softbox", data)
        scene.collection.objects.link(lamp)
        lamp.location = center + spec["distance"] * Vector(direction(spec["azimuth"], spec["elevation"]))
        lamp.rotation_euler = (center - lamp.location).to_track_quat("-Z", "Y").to_euler()

    camera = bpy.data.objects.new("Orbit", bpy.data.cameras.new("Orbit"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera.data.lens = RECIPE["focal_mm"]
    camera.data.sensor_width = RECIPE["sensor_mm"]
    camera.data.sensor_fit = "HORIZONTAL"
    scene.render.engine = RECIPE["engine"]
    device = cycles_render.gpu(bpy)
    scene.cycles.device = "GPU"
    scene.cycles.samples = RECIPE["samples"]
    scene.cycles.seed = RECIPE["cycles_seed"]
    scene.cycles.use_animated_seed = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.render.resolution_x = scene.render.resolution_y = RECIPE["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = RECIPE["color_management"]

    rotations = [Vector(direction(az, RECIPE["elevation_deg"])).to_track_quat("Z", "Y")
                 for az in RECIPE["azimuths_deg"]]
    tangent = RECIPE["sensor_mm"] / (2 * RECIPE["focal_mm"] * RECIPE["bbox_margin"])
    # Fit all eight corners in every view and share a single orbit radius.
    distances = []
    for rotation in rotations:
        projected = (corners - np.asarray(center)) @ np.array(rotation.to_matrix())
        distances.append(float(max(projected[:, 2] + abs(projected[:, :2]).max(1) / tangent)))
    distance = max(distances)

    def photograph(name, rotation):
        camera.location = center + rotation @ Vector((0, 0, distance))
        camera.rotation_euler = rotation.to_euler()
        scene.render.filepath = str((output / name).resolve())
        bpy.ops.render.render(write_still=True)

    for name, rotation in zip(VIEWS, rotations, strict=True):
        photograph(name, rotation)
    if pilot:
        for obj in imported:
            bpy.data.objects.remove(obj, do_unlink=True)
        mesh = bpy.data.meshes.new("Replayed target")
        mesh.from_pydata((replay - shift) * scale, [], faces)
        mesh.polygons.foreach_set("use_smooth", smooth)
        mesh.materials.append(material(bpy, "Clay", RECIPE["clay_linear_rgb"]))
        mesh.update()
        scene.collection.objects.link(bpy.data.objects.new("Replayed target", mesh))
        photograph("target-clay.png", rotations[0])
    return dict(bounds_m_zup=[lo.tolist(), hi.tolist()], triangles=len(faces), device=device,
                render_scale=scale, render_translation_m_zup=shift.tolist(), orbit_radius=distance,
                imported_materials=materials)
