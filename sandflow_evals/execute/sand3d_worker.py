"""Sand3D 1.x parts and flat contracts, inside the Blender namespace."""
import ast
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np
import sand3d
import trimesh
from sand3d import edit


def run(program, destination, soft=False, form="parts", preserve_materials=False):
    # Former module name.
    sys.modules["sky3d"] = sand3d
    sand3d._core.settled = True
    sand3d.empty_scene()
    original = edit._boolean

    def boolean(*args, **kwargs):
        strict = getattr(edit, "strict", None)
        with strict() if strict and not soft else nullcontext():
            return original(*args, **kwargs)

    edit._boolean = boolean
    if preserve_materials:
        from sand3d import materials
        from sandflow_evals.execute.color_bounds import bound_rgb

        parse_color = materials._hex

        def parse_bounded_color(color, name="color"):
            return parse_color(bound_rgb(color), name)

        materials._hex = parse_bounded_color
        try:
            return build(program, destination, form, preserve_materials)
        finally:
            materials._hex = parse_color
    return build(program, destination, form, preserve_materials)


def build(program, destination, form, preserve_materials):
    tree = ast.parse(program, filename="program.py")
    if form == "flat":
        # A flat program builds its solid as a module: what it leaves in the scene is the object.
        exec(compile(tree, "program.py", "exec"), {"__name__": "__main__"})
    else:
        root = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
        scope = {"__name__": "__sand3d__"}
        exec(compile(tree, "program.py", "exec"), scope)
        part = scope[root.name]()
        if isinstance(part, sand3d.Handle):
            part = part.root
        keep = {part, *part.children_recursive}
        for obj in list(bpy.data.objects):
            if obj not in keep:
                bpy.data.objects.remove(obj, do_unlink=True)
    if preserve_materials:
        from sandflow_evals.execute.material_glb import export
        from sandflow_evals.execute.color_bounds import bounded_function
        from sand3d import materials

        # Resolve Sand3D color functions to linear corner attributes on their native materials.
        with ExitStack() as surfaces:
            functions = materials.FUNCTIONS.copy()
            surfaces.callback(materials.FUNCTIONS.update, functions)
            materials.FUNCTIONS.update({key: bounded_function(fn) for key, fn in functions.items()})
            for obj in bpy.context.scene.objects:
                if obj.parent is None:
                    surfaces.enter_context(materials.exporting(obj))
            return export(destination, unit_scale=.001)
    bpy.ops.export_scene.gltf(filepath=str(Path("native.glb").resolve()), export_format="GLB", export_apply=True)
    scene = trimesh.load_scene("native.glb", process=False)
    mesh = scene.to_mesh()
    if not len(mesh.faces):
        raise ValueError("The program left no mesh faces")
    mesh.vertices = np.asarray(mesh.vertices) * .001  # Sand3D millimetres to glTF metres.
    mesh.export(destination)
    return {"glb_unit": "m"}


if __name__ == "__main__":
    # Like the CadQuery worker: time the program and its export, not Blender start-up or imports.
    start = time.monotonic()
    try:
        details = run(Path(sys.argv[1]).read_text(), sys.argv[2], sys.argv[4] == "soft", sys.argv[5],
                      "--preserve-materials" in sys.argv[6:])
        row = {"status": "OK", "error": None, **details}
    except BaseException as error:
        row = {"status": "ERR_EXEC", "error": f"{type(error).__name__}: {error}"}
    row["latency_s"] = time.monotonic() - start
    Path(sys.argv[3]).write_text(json.dumps(row))
