"""Apply the same clay shader to both sides of the frozen Sand3D-Bench orbit."""
import argparse
from itertools import product
import inspect
import json
from pathlib import Path

from . import render as frozen


def bound_surface(path):
    import numpy as np
    import trimesh

    scene = trimesh.load_scene(path, process=False)
    vertices = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name]
        if isinstance(mesh, trimesh.Trimesh) and len(mesh.faces):
            points = mesh.vertices[mesh.referenced_vertices]
            vertices.append(trimesh.transform_points(points, transform))
    if not vertices:
        raise ValueError(f"No GLB surface: {path.name}")
    points = np.concatenate(vertices)[:, [0, 2, 1]]
    points[:, 1] *= -1
    return points


def render(asset, receipt, out, *, reference):
    import bpy
    import numpy as np
    from mathutils import Matrix, Vector

    bounds = np.asarray(receipt["bounds_m_zup"], dtype=np.float32)
    clay_objects = []

    def read_stage(bpy, path):
        if reference:
            points, faces, smooth = frozen.read_stage(bpy, path)
        else:
            points = np.asarray(list(product(*zip(*bounds))), dtype=np.float32)
            faces, smooth = (), ()
            generated = bound_surface(path)
            lo, hi = generated.min(0), generated.max(0)
            extent = float(max(hi - lo))
            if not np.isfinite(generated).all() or extent <= 0:
                raise ValueError(f"Invalid prediction extent: {path}")
            origin = [*((lo[:2] + hi[:2]) / 2), lo[2]]
            ratio = float(np.ptp(bounds, axis=0).max()) / extent
            placement = (Matrix.Translation(Vector(receipt["render_translation_m_zup"]))
                         @ Matrix.Scale(ratio, 4) @ Matrix.Translation(-Vector(origin)))
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.context.scene.unit_settings.system = "METRIC"
            bpy.context.scene.unit_settings.scale_length = 1
            if bpy.ops.import_scene.gltf(filepath=str(path.resolve())) != {"FINISHED"}:
                raise ValueError(f"Cannot import {path}")
            for obj in list(bpy.context.scene.objects):
                if obj.type in {"CAMERA", "LIGHT"}:
                    bpy.data.objects.remove(obj, do_unlink=True)
            for obj in bpy.context.scene.objects:
                if obj.parent is None:
                    obj.matrix_world = placement @ obj.matrix_world

        if not np.array_equal(np.stack((points.min(0), points.max(0))), bounds):
            raise ValueError("Clay scene bounds differ from the frozen input")
        clay = frozen.material(bpy, "Clay", frozen.RECIPE["clay_linear_rgb"])
        for obj in bpy.context.scene.objects:
            if obj.type != "MESH":
                continue
            obj.data.materials.clear()
            obj.data.materials.append(clay)
            obj.material_slots[0].link = "DATA"
            for slot in obj.material_slots:
                if slot.material != clay:
                    raise ValueError(f"No clay override on {obj.name}")
            clay_objects.append(obj.name)
        if not clay_objects:
            raise ValueError(f"No clay mesh in {path}")
        return points, faces, smooth

    # Keep the checksummed USD recipe intact. Change the loader, shader and compute device.
    scope = frozen.render.__globals__ | {"read_stage": read_stage, "export_target": lambda _path, points, _faces: points}
    source = inspect.getsource(frozen.render)
    gpu_setup = '    device = cycles_render.gpu(bpy)\n    scene.cycles.device = "GPU"'
    if source.count(gpu_setup) != 1:
        raise ValueError("Unexpected frozen Cycles device selector")
    source = source.replace(gpu_setup, '    device = "CPU"\n    scene.cycles.device = "CPU"')
    exec(compile(source, frozen.__file__, "exec"), scope)
    stats = scope["render"](asset, out)
    for name in ("bounds_m_zup", "render_scale", "render_translation_m_zup", "orbit_radius"):
        if stats[name] != receipt[name]:
            raise ValueError(f"Clay {name} does not match the archived input")
    return dict(stats, material="clay", clay_linear_rgb=frozen.RECIPE["clay_linear_rgb"],
                recipe_sha256=frozen.recipe_digest(), meshes=len(clay_objects))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("asset", "receipt", "out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = render(args.asset, json.loads(args.receipt.read_text()), args.out, reference=args.reference)
    (args.out / "render.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
