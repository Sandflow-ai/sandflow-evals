"""Run the upstream group-level encoder metrics on a Sandflow receipt directory."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from sandflow_evals.execute.blender import CORE, run_blender
from .dataset import VIEWS, download


def run_metric(module, group, data, name, options):
    """Invoke the frozen upstream metric with a prepared view-aligned group."""
    base = ["--model", group.name, "--results-root", str(group.parent), "--data-root", str(data)]
    subprocess.run(
        [sys.executable, "-m", f"sandflow_evals.vendor.code3d.metrics.{module}", *base, *options],
        check=True,
    )
    return json.loads((group / "_metrics" / f"{name}.json").read_text())


def score(out, mode, targets, rows, *, metrics_filter=None, neutral_meshes=False,
          encoder_paths=None):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        group = root / "results" / "evaluation"
        data = root / "data"
        names = {row["item"]: row for row in rows}
        for item, row in names.items():
            reference = data / item
            (reference / "images").mkdir(parents=True)
            for view in VIEWS:
                image = download(f"3DCodeBench_ModelLogs/inputs/{item}/images/{view}")
                (reference / "images" / view).symlink_to(image)
            (reference / "prompt_description.txt").symlink_to(download(f"3DCodeBench/{item}/prompt_description.txt"))
            (reference / "glb").mkdir()
            if targets[item].exists():
                (reference / "glb" / f"{item}.glb").symlink_to(targets[item].resolve())
            directory = group / item
            (directory / "renders").mkdir(parents=True)
            (directory / "prompt.txt").symlink_to(reference / "prompt_description.txt")
            if row["exec"]:
                (directory / "glb").mkdir()
                mesh = out / "items" / item / mode / "mesh.glb"
                local = directory / "glb" / f"{item}.glb"
                if neutral_meshes:
                    import trimesh

                    geometry = trimesh.load_scene(mesh, process=False).to_mesh()
                    trimesh.Trimesh(geometry.vertices, geometry.faces, process=False).export(local)
                else:
                    local.write_bytes(mesh.read_bytes())
                adapter = directory / "load.py"
                adapter.write_text(f"import bpy\nbpy.ops.import_scene.gltf(filepath='glb/{item}.glb')\n")
                proc = run_blender(CORE / "render.py", directory, "--", "--blender-render",
                                   "--script", "load.py", "--output-dir", "renders")
                if proc.returncode or not all((directory / "renders" / view).is_file() for view in VIEWS):
                    row["encoder_render_error"] = (proc.stderr or proc.stdout)[-1500:]
        metrics = [
            ("shape_uni3d", "shape_uni3d", ["--task", "text_to_3d" if mode == "text" else "image_to_3d"],
             {"cos_3d_3d": "uni3d", "cos_text_3d" if mode == "text" else "cos_image_3d": "uni3d_cross"}),
        ]
        for encoder in ("siglip2", "dinov3"):
            options = ["--encoder", encoder]
            if encoder_paths and encoder in encoder_paths:
                options.extend(("--encoder-id", str(encoder_paths[encoder])))
            metrics.append(("image_similarity", f"image_similarity_{encoder}", options, {"score_mean": encoder}))
        if mode == "text":
            metrics.append(("text_image_similarity", "text_image_similarity_siglip2", [], {"render_mean": "siglip2_text"}))
        for module, name, options, fields in metrics:
            if metrics_filter is not None and module not in metrics_filter:
                continue
            report = run_metric(module, group, data, name, options)
            for result in report["per_instance"]:
                names[result["instance"]].update({f"official_{dest}": result.get(source) for source, dest in fields.items()})
