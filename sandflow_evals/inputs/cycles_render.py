"""Render exact compiled GLBs with reproducible Cycles GPU lighting.

Run one object per process to bound Blender memory use.
"""

import argparse
import colorsys
import json
import math
import random
import time
from pathlib import Path

FAMILIES = ("studio", "soleil", "couvert", "ambiance")


def parameters(seed, family):
    rng = random.Random(seed)
    p = dict(
        seed=seed,
        family=family,
        resolution=512,
        samples=64,
        denoising=True,
        view_transform="AgX",
        blender="4.5.3",
        camera=dict(
            azimuth=rng.uniform(0, 360),
            elevation=rng.uniform(8, 40),
            focal_mm=rng.uniform(35, 85),
            sensor_mm=36,
            margin=1.05,
        ),
        floor=dict(
            value=rng.uniform(0.08 if family == "ambiance" else 0.3, 0.8),
            roughness=rng.uniform(0.3, 0.9),
        ),
        lights=[],
    )

    def lamp(kind, power, az, el, color, size=2, temperature=None):
        p["lights"].append(
            dict(
                kind=kind,
                power=power,
                azimuth=az,
                elevation=el,
                color=color,
                size=size,
                distance=6,
                angle_deg=0.5,
                temperature_kelvin=temperature,
            )
        )

    def kelvin():
        t = rng.uniform(3500, 7500)
        # Tanner Helland approximation; RGB values and temperature both recorded.
        v = t / 100
        rgb = (
            255 if v <= 66 else 329.698727446 * (v - 60) ** -0.1332047592,
            99.4708025861 * math.log(v) - 161.1195681661
            if v <= 66
            else 288.1221695283 * (v - 60) ** -0.0755148492,
            255
            if v >= 66
            else (0 if v <= 19 else 138.5177312231 * math.log(v - 10) - 305.0447927307),
        )
        return [max(0, min(1, c / 255)) for c in rgb], t

    k = rng.uniform(0, 360)
    if family == "studio":
        p["world"] = dict(color=[0.8] * 3, strength=0.25)
        for energy, az, el, size in (
            (900, k, rng.uniform(35, 60), 3),
            (300, k + 120, rng.uniform(20, 40), 4),
            (400, k + 180, rng.uniform(50, 70), 2),
        ):
            rgb, t = kelvin()
            lamp("AREA", energy, az, el, rgb, size, t)
    elif family == "soleil":
        p["world"] = dict(color=[0.45, 0.6, 0.85], strength=0.6)
        lamp("SUN", rng.uniform(3, 5), k, rng.uniform(20, 70), [1, 0.95, 0.85])
    elif family == "couvert":
        p["world"] = dict(color=[0.85, 0.88, 0.92], strength=1.2)
    else:
        p["world"] = dict(color=[0.02, 0.02, 0.03], strength=1)
        for energy, az, el in (
            (1200, k, rng.uniform(30, 55)),
            (900, k + 160, rng.uniform(20, 40)),
        ):
            lamp(
                "AREA",
                energy,
                az,
                el,
                list(colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.2, 0.7), 1)),
                1.5,
            )
    return p


def projected_frame(points, rotation, center, focal_mm, margin):
    """Smallest perspective frustum containing every vertex, with free XY shift.

    In camera coordinates depth is distance-z. Each vertex imposes an interval
    on the camera X/Y location. Intersect these intervals and bisect distance.
    Rotation stays fixed; no sphere or bounding-box corners enter the fit.
    """
    import numpy as np

    q = (points - center) @ rotation
    tangent = 18 / focal_mm / margin

    def intervals(distance):
        half = (distance - q[:, 2]) * tangent
        return (q[:, :2] - half[:, None]).max(0), (q[:, :2] + half[:, None]).min(0)

    low = float(q[:, 2].max()) + 0.01
    high = max(low + 1, 1.0)
    while True:
        a, b = intervals(high)
        if (a <= b).all():
            break
        high = low + 2 * (high - low)
    for _ in range(48):
        mid = (low + high) / 2
        a, b = intervals(mid)
        if (a <= b).all():
            high = mid
        else:
            low = mid
    a, b = intervals(high)
    xy = (a + b) / 2
    location = center + rotation @ np.array([*xy, high])
    projected = (q[:, :2] - xy) / (high - q[:, 2, None]) / (18 / focal_mm)
    return location, dict(distance=high, margin=margin,
                         projected_bounds=[projected.min(0).tolist(), projected.max(0).tolist()],
                         method="projected_vertices_perspective")


def gpu(bpy):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            devices = [d for d in prefs.devices if d.type == backend]
            if devices:
                for d in prefs.devices:
                    d.use = d.type == backend
                return dict(backend=backend, devices=[d.name for d in devices])
        except (TypeError, RuntimeError):
            pass
    raise RuntimeError("No OptiX or CUDA GPU available for Cycles")


def render(glb, out, seed, replay=None, families=FAMILIES):
    started = time.perf_counter()
    import bpy
    import numpy as np
    from mathutils import Vector

    out.mkdir(parents=True, exist_ok=True)
    device = gpu(bpy)
    for collection in (bpy.data.objects, bpy.data.materials):
        for item in list(collection):
            collection.remove(item, do_unlink=True)
    bpy.ops.import_scene.gltf(filepath=str(glb.resolve()))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError("GLB contains no mesh")
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    if max(hi - lo) <= 0:
        raise ValueError("Degenerate mesh")
    scale = 2 / max(hi - lo)
    shift = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    for o in [o for o in bpy.data.objects if o.parent is None]:
        o.location = (o.location - shift) * scale
        o.scale *= scale
    bpy.context.view_layer.update()
    center = Vector((0, 0, (hi.z - lo.z) * scale / 2))
    radius = (hi - lo).length * scale / 2
    points = []
    deps = bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        evaluated = obj.evaluated_get(deps)
        mesh = evaluated.to_mesh()
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        transform = np.array(evaluated.matrix_world)
        points.append(co.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3])
        evaluated.to_mesh_clear()
    points = np.concatenate(points)
    materials = sorted({m.name for o in meshes for m in o.data.materials if m})
    for o in meshes:
        o.pass_index = 1
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam

    def aim(obj, az, el, dist):
        a, e = math.radians(az), math.radians(el)
        obj.location = (
            center
            + Vector(
                (math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e))
            )
            * dist
        )
        obj.rotation_euler = (center - obj.location).to_track_quat("-Z", "Y").to_euler()

    world = bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "AgX"
    # Save the object-index mask via compositor; floor and lamps have index zero.
    scene.view_layers[0].use_pass_object_index = True
    scene.use_nodes = True
    nt = scene.node_tree
    nt.nodes.clear()
    layers = nt.nodes.new("CompositorNodeRLayers")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(layers.outputs["Image"], comp.inputs[0])
    mask = nt.nodes.new("CompositorNodeOutputFile")
    mask.base_path = str(out.resolve())
    mask.format.file_format = "PNG"
    mask.format.color_mode = "BW"
    mask.format.color_depth = "8"
    nt.links.new(layers.outputs["IndexOB"], mask.inputs[0])
    import_seconds = time.perf_counter() - started
    result = []
    from PIL import Image

    for j, family in enumerate(FAMILIES):
        if family not in families:
            continue
        begin = time.perf_counter()
        p = replay[family] if replay else parameters(seed * 100 + j, family)
        p = dict(
            p,
            device=device,
            normalization=dict(scale=scale, shift=list(shift)),
            material_names=materials,
            radius=radius,
            center=list(center),
        )
        added = []
        bg = world.node_tree.nodes.get("Background")
        bg.inputs["Color"].default_value = (*p["world"]["color"], 1)
        bg.inputs["Strength"].default_value = p["world"]["strength"]
        bpy.ops.mesh.primitive_plane_add(size=120)
        floor = bpy.context.object
        floor.name = "floor"
        added.append(floor)
        mat = bpy.data.materials.new("floor")
        mat.use_nodes = True
        bs = mat.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Base Color"].default_value = (*([p["floor"]["value"]] * 3), 1)
        bs.inputs["Roughness"].default_value = p["floor"]["roughness"]
        floor.data.materials.append(mat)
        for l in p["lights"]:
            data = bpy.data.lights.new("light", l["kind"])
            data.energy = l["power"]
            data.color = l["color"]
            if l["kind"] == "AREA":
                data.size = l["size"]
            else:
                data.angle = math.radians(l["angle_deg"])
            o = bpy.data.objects.new("light", data)
            scene.collection.objects.link(o)
            added.append(o)
            aim(o, l["azimuth"], l["elevation"], l["distance"])
        c = p["camera"]
        cam.data.type = "PERSP"
        cam.data.lens = c["focal_mm"]
        cam.data.sensor_width = c["sensor_mm"]
        distance = radius / math.sin(math.atan(18 / c["focal_mm"])) * c["margin"]
        c["target"] = list(center)
        cam.data.clip_start = 0.001
        cam.data.clip_end = max(1000, distance * 10)
        aim(cam, c["azimuth"], c["elevation"], distance)
        bpy.context.view_layer.update()
        margin = random.Random(p["seed"] + 701).uniform(1.05, 1.35)
        location, framing = projected_frame(points, np.array(cam.matrix_world)[:3, :3],
                                             np.array(center), c["focal_mm"], margin)
        cam.location = Vector(location)
        c.update(framing)
        c["initial_target"] = list(center)
        c["target"] = list(cam.location - cam.rotation_euler.to_matrix().col[2] * c["distance"])
        c["location"] = list(cam.location)
        c["rotation_euler"] = list(cam.rotation_euler)
        scene.cycles.seed = p["seed"]
        scene.cycles.use_animated_seed = False
        mask.file_slots[0].path = family + "-mask-"
        scene.render.filepath = str((out / (family + ".png")).resolve())
        t = time.perf_counter()
        bpy.ops.render.render(write_still=False)
        seconds = time.perf_counter() - t
        bpy.data.images["Render Result"].save_render(scene.render.filepath, scene=scene)
        maskpath = out / (family + "-mask-0001.png")
        m = np.array(Image.open(maskpath)) > 0
        rgb = np.array(Image.open(out / (family + ".png")).convert("RGB")) / 255
        lum = rgb @ np.array([0.2126, 0.7152, 0.0722])
        qc = dict(
            border=bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()),
            tiny=bool(m.mean() < 0.05),
            dark=bool(lum.mean() < 0.08),
            bright=bool(lum.mean() > 0.95),
            occupancy=float(m.mean()),
            luminance=float(lum.mean()),
            object_luminance=float(lum[m].mean()) if m.any() else None,
        )
        result.append(
            dict(
                setting=family,
                parameters=p,
                render_seconds=seconds,
                total_seconds=time.perf_counter() - begin + import_seconds / 4,
                qc=qc,
            )
        )
        (out / "results.json").write_text(json.dumps(result, indent=2))
        for o in added:
            bpy.data.objects.remove(o, do_unlink=True)
    (out / "object.json").write_text(
        json.dumps(
            dict(
                material_names=materials,
                import_seconds=import_seconds,
                wall_seconds=time.perf_counter() - started,
                device=device,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("glb", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=20261116)
    p.add_argument("--replay", type=Path)
    p.add_argument("--family", choices=FAMILIES, action="append")
    a = p.parse_args()
    render(
        a.glb, a.output, a.seed, json.loads(a.replay.read_text()) if a.replay else None,
        a.family or FAMILIES
    )
