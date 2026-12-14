"""Render fixed Cycles benchmark orbit views and contact sheets."""



import argparse
import json
import math
import os
import re
import time
from pathlib import Path


from sandflow_evals.inputs.cycles_render import gpu, projected_frame


SHEET = 1024


CONTRAST_MIN = 0.5


BENCH_PALETTE = (1.0, 0.75, 0.5, 0.2)


ORTHO = {
    "front": (90, 0, 0), "right": (90, 0, 90), "back": (90, 0, 180),
    "left": (90, 0, -90), "top": (0, 0, 0),
}


def part_of(name):
    return re.sub(r"\.\d+$", "", name.split("|")[0])


def srgb_to_linear(c):
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def lightness(linear_rgb):
    """CIE L* (D65) of a linear RGB colour; works on numpy arrays (..., 3) too."""
    y = (0.2126729 * linear_rgb[..., 0] + 0.7151522 * linear_rgb[..., 1] + 0.0721750 * linear_rgb[..., 2]
         if hasattr(linear_rgb, "shape") else
         0.2126729 * linear_rgb[0] + 0.7151522 * linear_rgb[1] + 0.0721750 * linear_rgb[2])
    if hasattr(y, "shape"):
        import numpy as np

        return np.where(y > 0.008856, 116 * np.cbrt(y) - 16, 903.3 * y)
    return 116 * y ** (1 / 3) - 16 if y > 0.008856 else 903.3 * y


def silhouette_contrast(rgb8, mask, inner=2, outer=3, threshold=10):
    """Share of silhouette pairs (pixel `inner` px inside, `outer` px outside) with dL* >= threshold."""
    import numpy as np

    lin = np.where(rgb8 <= 10, rgb8 / 255 / 12.92, ((rgb8 / 255 + 0.055) / 1.055) ** 2.4)
    lum = lightness(lin)
    diffs = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        def shift(a, k):
            return np.roll(np.roll(a, k * dy, 0), k * dx, 1)

        ok = mask & ~shift(mask, -1) & shift(mask, inner) & ~shift(mask, -outer)
        ok[:4] = ok[-4:] = False
        ok[:, :4] = ok[:, -4:] = False
        diffs.append(np.abs(shift(lum, inner) - shift(lum, -outer))[ok])
    d = np.concatenate(diffs)
    if not d.size:
        return dict(pairs=0, share=None, median_dl=None)
    return dict(pairs=int(d.size), share=float((d >= threshold).mean()), median_dl=float(np.median(d)))


def bench_backgrounds():
    return [dict(kind="solid", color=[level] * 3) for level in BENCH_PALETTE]


def bench_parameters():
    lighting = dict(seed=0, family="studio", resolution=512, samples=64, denoising=True,
                    view_transform="AgX", blender="4.5.3", world=dict(color=[0.8] * 3, strength=0.25),
                    lights=[dict(kind="AREA", power=w, azimuth=az, elevation=el, color=[1.0] * 3,
                                 size=size, distance=6, temperature_kelvin=None)
                            for w, az, el, size in ((900, 315, 45, 3), (300, 75, 30, 4), (400, 135, 60, 2))])
    camera = dict(elevation=30, focal_mm=50, sensor_mm=36, margin=1.15)
    orbit = dict(lighting, bench=True, orbit_start_azimuth=45,
                 views=[dict(camera, view=k, azimuth=az) for k, az in enumerate((45, 135, 225, 315))])
    return orbit


def background_image(b, rng_seed, size=SHEET):
    import numpy as np

    h = w = size
    c = np.array(b["color"], np.float32)
    img = np.ones((h, w, 3), np.float32) * c
    if b["kind"] == "gradient":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / (h - 1)
        t = {"vertical": yy, "diagonal": (xx + yy) / 2,
             "radial": np.clip(np.hypot(xx - 0.5, yy - 0.45) / 0.75, 0, 1)}[b["shape"]]
        img = c * (1 - t[..., None]) + np.array(b["color2"], np.float32) * t[..., None]
    elif b["kind"] == "paper":
        rng = np.random.default_rng(rng_seed)
        img = img + rng.normal(0, b["grain"], (h, w, 1)).astype(np.float32)
        if b["grid"]:
            s = b["spacing"]
            idx = np.arange(w)
            line = (idx % s == 0).astype(np.float32) * b["line_alpha"]
            if b["major_every"]:
                line = np.maximum(line, (idx % (s * b["major_every"]) == 0) * min(1, b["line_alpha"] * 2))
            a = np.maximum(line[None, :], line[:, None])[..., None]
            img = img * (1 - a) + np.array(b["line_color"], np.float32) * a
    return np.clip(img, 0, 1)


def to_srgb8(x):
    import numpy as np

    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


class Scene:
    def __init__(self, glb, use_gpu=True):
        import bpy
        import numpy as np
        from mathutils import Vector

        self.bpy, self.np = bpy, np
        self.device = gpu(bpy) if use_gpu else dict(backend="CPU", devices=[])
        for collection in (bpy.data.objects, bpy.data.materials):
            for item in list(collection):
                collection.remove(item, do_unlink=True)
        t = time.perf_counter()
        bpy.ops.import_scene.gltf(filepath=str(Path(glb).resolve()))
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        if not meshes:
            raise ValueError("GLB contains no mesh")
        bpy.context.view_layer.update()
        # Same normalisation as cycles_render.render: translation + uniform scale only.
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
        self.extent = [float(v) for v in (hi - lo) * scale]
        self.center = Vector((0, 0, (hi.z - lo.z) * scale / 2))
        self.radius = (hi - lo).length * scale / 2
        self.normalization = dict(scale=scale, shift=list(shift))
        points = []
        deps = bpy.context.evaluated_depsgraph_get()
        for obj in meshes:
            ev = obj.evaluated_get(deps)
            mesh = ev.to_mesh()
            co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", co)
            m = np.array(ev.matrix_world)
            points.append(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
            ev.to_mesh_clear()
        self.points = np.concatenate(points)
        self.parts = sorted({part_of(o.name) for o in meshes})
        ids = {p: i + 1 for i, p in enumerate(self.parts)}
        for o in meshes:
            o.pass_index = ids[part_of(o.name)]
        self.materials = sorted({m.name for o in meshes for m in o.data.materials if m})
        self.import_seconds = time.perf_counter() - t
        scene = self.scene = bpy.context.scene
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.threads_mode = "FIXED"
        # Several objects may share one VM: the production worker sets this per process.
        scene.render.threads = int(os.environ.get("CYCLES_THREADS", "4"))
        scene.render.engine = "CYCLES"
        scene.cycles.device = "GPU" if use_gpu else "CPU"
        scene.view_settings.view_transform = "AgX"
        scene.cycles.use_animated_seed = False
        cam = self.cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
        scene.collection.objects.link(cam)
        scene.camera = cam
        cam.data.clip_start = 0.001
        world = bpy.data.worlds.new("world")
        scene.world = world
        world.use_nodes = True
        self.background = world.node_tree.nodes.get("Background")
        layer = scene.view_layers[0]
        layer.use_pass_object_index = layer.use_pass_z = layer.use_pass_normal = True
        layer.use_pass_diffuse_color = layer.use_pass_glossy_color = layer.use_pass_transmission_color = True
        scene.use_nodes = True
        nt = scene.node_tree
        nt.nodes.clear()
        rl = nt.nodes.new("CompositorNodeRLayers")
        nt.links.new(rl.outputs["Image"], nt.nodes.new("CompositorNodeComposite").inputs[0])
        self.outputs = {}
        for name, socket, mode, fmt in (("mask", "IndexOB", "BW", "PNG"), ("index", "IndexOB", "BW", "OPEN_EXR"),
                                        ("depth", "Depth", "BW", "OPEN_EXR"), ("normal", "Normal", "RGB", "OPEN_EXR"),
                                        ("diffcol", "DiffCol", "RGB", "OPEN_EXR"), ("glosscol", "GlossCol", "RGB", "OPEN_EXR"),
                                        ("transcol", "TransCol", "RGB", "OPEN_EXR")):
            node = nt.nodes.new("CompositorNodeOutputFile")
            node.format.file_format = fmt
            node.format.color_mode = mode
            node.format.color_depth = "8" if fmt == "PNG" else "32"
            node.file_slots[0].path = name + "-"
            nt.links.new(rl.outputs[socket], node.inputs[0])
            self.outputs[name] = node
        self.added = []

    # -- helpers
    def outputs_on(self, names, folder):
        for k, node in self.outputs.items():
            node.mute = k not in names
            node.base_path = str(Path(folder).resolve())

    def written(self, folder, name):
        return Path(folder) / f"{name}-{self.scene.frame_current:04d}.{'png' if name == 'mask' else 'exr'}"

    def read_exr(self, path, channels):
        np = self.np
        img = self.bpy.data.images.load(str(path))
        w, h = img.size
        a = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(a)
        self.bpy.data.images.remove(img)
        path.unlink()
        return a.reshape(h, w, 4)[::-1, :, :channels].copy()  # Blender rows are bottom-up

    def clear_added(self):
        for o in self.added:
            self.bpy.data.objects.remove(o, do_unlink=True)
        self.added = []

    def lights(self, p, azimuth_offset=0.0):
        from mathutils import Vector

        bpy = self.bpy
        self.background.inputs["Color"].default_value = (*p["world"]["color"], 1)
        self.background.inputs["Strength"].default_value = p["world"]["strength"]
        for l in p["lights"]:
            data = bpy.data.lights.new("light", l["kind"])
            data.energy, data.color = l["power"], l["color"]
            if l["kind"] == "AREA":
                data.size = l["size"]
            else:
                data.angle = math.radians(l["angle_deg"])
            o = bpy.data.objects.new("light", data)
            self.scene.collection.objects.link(o)
            self.added.append(o)
            a, e = math.radians(l["azimuth"] + azimuth_offset), math.radians(l["elevation"])
            o.location = self.center + Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a),
                                               math.sin(e))) * l["distance"]
            o.rotation_euler = (self.center - o.location).to_track_quat("-Z", "Y").to_euler()

    def floor(self, f):
        """Floor of an orbit attempt: plain, line grid (brick mortar) or checker, world-space."""
        bpy = self.bpy
        bpy.ops.mesh.primitive_plane_add(size=120)
        floor = bpy.context.object
        floor.name = "floor"
        floor.pass_index = 0
        self.added.append(floor)
        mat = bpy.data.materials.new("floor")
        mat.use_nodes = True
        nt = mat.node_tree
        bs = nt.nodes.get("Principled BSDF")
        bs.inputs["Roughness"].default_value = f["roughness"]
        lin = (*srgb_to_linear(f["color"]), 1)
        if f["kind"] == "plain":
            bs.inputs["Base Color"].default_value = lin
        else:
            coords = nt.nodes.new("ShaderNodeTexCoord")
            mapping = nt.nodes.new("ShaderNodeMapping")
            mapping.inputs["Location"].default_value = (*f["offset"], 0)
            mapping.inputs["Rotation"].default_value = (0, 0, math.radians(f["rotation_deg"]))
            nt.links.new(coords.outputs["Object"], mapping.inputs["Vector"])
            lin2 = (*srgb_to_linear(f["color2"]), 1)
            if f["kind"] == "grid":
                tex = nt.nodes.new("ShaderNodeTexBrick")
                tex.offset, tex.squash = 0.0, 1.0
                tex.inputs["Color1"].default_value = tex.inputs["Color2"].default_value = lin
                tex.inputs["Mortar"].default_value = lin2
                tex.inputs["Scale"].default_value = 1.0
                tex.inputs["Mortar Size"].default_value = f["line_width"]
                tex.inputs["Mortar Smooth"].default_value = 0.0
                tex.inputs["Bias"].default_value = 0.0
                tex.inputs["Brick Width"].default_value = f["spacing"]
                tex.inputs["Row Height"].default_value = f["spacing"]
            else:
                tex = nt.nodes.new("ShaderNodeTexChecker")
                tex.inputs["Color1"].default_value, tex.inputs["Color2"].default_value = lin, lin2
                tex.inputs["Scale"].default_value = 1 / f["spacing"]
            nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
            nt.links.new(tex.outputs["Color"], bs.inputs["Base Color"])
        floor.data.materials.append(mat)

    def aim(self, azimuth, elevation):
        from mathutils import Vector

        a, e = math.radians(azimuth), math.radians(elevation)
        d = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
        self.cam.location = self.center + d * 10
        self.cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        self.bpy.context.view_layer.update()

    def frame_perspective(self, c, reuse=False):
        from mathutils import Vector

        np = self.np
        cam = self.cam
        cam.data.type = "PERSP"
        cam.data.lens, cam.data.sensor_width, cam.data.sensor_fit = c["focal_mm"], c["sensor_mm"], "AUTO"
        if reuse and "location" in c:
            cam.location, cam.rotation_euler = c["location"], c["rotation_euler"]
            cam.data.clip_end = max(1000, c["distance"] * 10)
            return
        self.aim(c["azimuth"], c["elevation"])
        loc, framing = projected_frame(self.points, np.array(cam.matrix_world)[:3, :3],
                                       np.array(self.center), c["focal_mm"], c["margin"])
        cam.location = Vector(loc)
        cam.data.clip_end = max(1000, framing["distance"] * 10)
        c.update(framing)
        self.record_camera(c)

    def frame_ortho_fit(self, c):
        """Orthographic 3/4 view: rotation from azimuth/elevation, fit the projected vertices."""
        from mathutils import Vector

        np = self.np
        cam = self.cam
        cam.data.type = "ORTHO"
        cam.data.sensor_fit = "AUTO"
        self.aim(c["azimuth"], c["elevation"])
        rot = np.array(cam.matrix_world)[:3, :3]
        q = (self.points - np.array(self.center)) @ rot
        lo, hi = q.min(0), q.max(0)
        mid = (lo + hi) / 2
        cam.data.ortho_scale = float(max(hi[0] - lo[0], hi[1] - lo[1]) * c["margin"])
        cam.location = Vector(np.array(self.center) + rot @ np.array([mid[0], mid[1], hi[2] + 10]))
        cam.data.clip_end = 100
        c.update(ortho_scale=cam.data.ortho_scale, distance=float(hi[2] + 10),
                 method="projected_vertices_ortho")
        self.record_camera(c)

    def frame_axis(self, view, ortho_scale):
        from mathutils import Euler

        cam = self.cam
        cam.data.type = "ORTHO"
        cam.data.sensor_fit = "AUTO"
        cam.data.ortho_scale = ortho_scale
        cam.rotation_euler = Euler([math.radians(a) for a in ORTHO[view]])
        self.bpy.context.view_layer.update()
        look = -cam.matrix_world.to_3x3().col[2]
        cam.location = self.center - look * 10
        cam.data.clip_end = 100
        m = cam.matrix_world.to_3x3()
        c = dict(view=view, projection="ortho", ortho_scale=ortho_scale, distance=10,
                 rotation_euler_deg=list(ORTHO[view]), axis_look=[round(v, 6) for v in look],
                 axis_right=[round(v, 6) for v in m.col[0]], axis_up=[round(v, 6) for v in m.col[1]])
        self.record_camera(c)
        return c

    def record_camera(self, c):
        self.bpy.context.view_layer.update()
        c["location"] = list(self.cam.location)
        c["rotation_euler"] = list(self.cam.rotation_euler)
        c["target"] = list(self.cam.location + self.cam.matrix_world.to_3x3().col[2] * -c["distance"])
        c["type"] = self.cam.data.type

    def albedo_probe(self, folder, size=160):
        """Albedo lightness (L*) of the object's visible pixels from 3 views, no floor, 1 sample.

        Albedo per pixel: diffuse colour, or glossy / transmission colour where the
        diffuse one is black (metal, glass). Deterministic for a given GLB.
        """
        np = self.np
        self.clear_added()
        self.outputs_on({"index", "diffcol", "glosscol", "transcol"}, folder)
        values = []
        for az, el in ((45, 25), (225, 25), (135, 65)):
            self.frame_perspective(dict(azimuth=az, elevation=el, focal_mm=50, sensor_mm=36, margin=1.1))
            self.render(None, size, 1, True, 0)
            index = self.read_exr(self.written(folder, "index"), 1)[..., 0] > 0.5
            diff, gloss, trans = (self.read_exr(self.written(folder, k), 3) for k in ("diffcol", "glosscol", "transcol"))
            alb = np.where((diff.max(-1, keepdims=True) > 0.005), diff, np.maximum(gloss, trans))
            values.append(lightness(np.clip(alb[index], 0, 1)))
        self.outputs_on(set(), folder)
        lab = np.concatenate(values) if values else np.zeros(0)
        lab = lab[np.linspace(0, len(lab) - 1, min(len(lab), 6000)).astype(int)] if len(lab) else lab
        summary = dict(pixels=int(len(lab)))
        if len(lab):
            summary.update({f"l_p{q}": float(np.percentile(lab, q)) for q in (10, 50, 90)})
        return lab, summary

    def render(self, path, size, samples, transparent, seed):
        sc = self.scene
        sc.render.resolution_x = sc.render.resolution_y = size
        sc.cycles.samples = samples
        sc.cycles.use_denoising = samples > 1
        sc.cycles.filter_width = 1.5 if samples > 1 else 0.01
        sc.cycles.max_bounces = 12 if samples > 1 else 0
        sc.render.film_transparent = transparent
        sc.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
        sc.cycles.seed = seed % (2**31 - 1)  # recorded draws keep the full seed
        t = time.perf_counter()
        self.bpy.ops.render.render(write_still=False)
        seconds = time.perf_counter() - t
        if path is not None:
            self.bpy.data.images["Render Result"].save_render(str(path), scene=sc)
        return seconds


def orbit_attempt(s, out, p, env):
    from PIL import Image

    np = s.np
    s.clear_added()
    s.floor(env["floor"])
    s.lights(p)
    s.outputs_on({"mask"}, out)
    backdrop = env["backdrop"]
    transparent = backdrop["kind"] != "world"
    bg = background_image(backdrop, 0, 512) if transparent else None
    results = []
    for c in p["views"]:
        s.frame_perspective(c, reuse=p.get("bench", False))
        path = out / f"orbit-{c['view']}.png"
        seconds = s.render(path, 512, p["samples"], transparent, p["seed"] * 10 + c["view"])
        maskpath = s.written(out, "mask")
        m = np.array(Image.open(maskpath)) > 0
        maskpath.rename(out / f"orbit-{c['view']}-mask.png")
        if transparent:  # backdrop composited behind the floor horizon, in display space
            rgba = np.array(Image.open(path).convert("RGBA"), np.float32) / 255
            a = rgba[..., 3:]
            Image.fromarray(to_srgb8(rgba[..., :3] * a + bg * (1 - a))).save(path)
        rgb8 = np.array(Image.open(path).convert("RGB"))
        lum = rgb8 / 255 @ np.array([0.2126, 0.7152, 0.0722])
        qc = dict(border=bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()),
                  tiny=bool(m.mean() < 0.05), dark=bool(lum.mean() < 0.08),
                  bright=bool(lum.mean() > 0.95), occupancy=float(m.mean()),
                  luminance=float(lum.mean()), contrast=silhouette_contrast(rgb8, m))
        results.append(dict(view=c["view"], image=path.name, render_seconds=seconds, qc=qc))
    s.clear_added()
    return results


def min_contrast(views):
    shares = [v["qc"]["contrast"]["share"] for v in views if v["qc"]["contrast"]["share"] is not None]
    return min(shares) if shares else None


def orbit(s, out, p):
    """Render the fixed rig and keep the palette with the best silhouette contrast."""
    attempts = []
    environments = (dict(seed=0, floor=dict(kind="plain", color=b["color"], roughness=0.6), backdrop=b)
                    for b in bench_backgrounds())
    for k, env in enumerate(environments):
        views = orbit_attempt(s, out, p, env)
        attempts.append(dict(environment=env, views=views, min_contrast=min_contrast(views)))
        score = attempts[-1]["min_contrast"]
        if score is not None and score >= CONTRAST_MIN and k == 0:
            break
    best = max(range(len(attempts)), key=lambda j: attempts[j]["min_contrast"] or 0)
    if best != len(attempts) - 1:
        views = orbit_attempt(s, out, p, attempts[best]["environment"])
        attempts.append(dict(environment=attempts[best]["environment"], views=views,
                             min_contrast=min_contrast(views), replay_of=best))
    return attempts


def facets(record):
    """Flat keys to filter the bank (one value per key, no nesting)."""
    f = {}
    if "orbit" in record:
        o = record["orbit"]
        env = o["environment"]
        f.update(orbit_family=o["parameters"]["family"], orbit_floor=env["floor"]["kind"],
                 orbit_backdrop=env["backdrop"]["kind"], orbit_attempts=len(o["attempts"]),
                 orbit_min_contrast=o["min_contrast"])
    if "sheet" in record:
        sp, sh = record["sheet"]["parameters"], record["sheet"]
        f.update(sheet_layout=sp["layout"], sheet_with_iso=sp["with_iso"], sheet_style=sp["style"],
                 sheet_background=sp["background"]["kind"], sheet_labels=bool(sp["labels"]),
                 sheet_dimensions=bool(sh["dimensions_drawn"] and sh["dimensions_drawn"]["drawn"]),
                 sheet_iso_projection=sp["iso"]["projection"] if sp["with_iso"] else None,
                 sheet_min_contrast=sh["min_contrast"])
    if "albedo_probe" in record:
        f["object_lightness_p50"] = record["albedo_probe"].get("l_p50")
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bench", action="store_true", required=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--lines", default="orbit", choices=["orbit"])
    parser.add_argument("--samples", type=int, default=64)
    args = parser.parse_args()
    started = time.perf_counter()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    scene = Scene(args.glb, use_gpu=not args.cpu)
    record = dict(object_seed=0, device=scene.device, normalization=scene.normalization,
                  extent=scene.extent, center=list(scene.center), radius=scene.radius, parts=scene.parts,
                  material_names=scene.materials, import_seconds=scene.import_seconds)
    record["extent_program_units"] = [e / scene.normalization["scale"] for e in scene.extent]
    parameters = bench_parameters()
    parameters["samples"] = args.samples
    start_orbit = time.perf_counter()
    attempts = orbit(scene, out, parameters)
    final = attempts[-1]
    record["orbit"] = dict(parameters=parameters, environment=final["environment"], views=final["views"],
                           min_contrast=final["min_contrast"],
                           attempts=[dict(environment=a["environment"], min_contrast=a["min_contrast"],
                                          render_seconds=sum(v["render_seconds"] for v in a["views"]),
                                          replay_of=a.get("replay_of")) for a in attempts],
                           wall_seconds=time.perf_counter() - start_orbit)
    record["facets"] = facets(record)
    record["wall_seconds"] = time.perf_counter() - started
    (out / "record.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
