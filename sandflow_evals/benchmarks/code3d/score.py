"""Sandflow F-Score@2% and the official 3DCodeBench shape score."""
from pathlib import Path

import numpy as np

from sandflow_evals.metrics.geometry import load_mesh
from sandflow_evals.metrics.rigid import compare
from sandflow_evals.vendor.code3d.metrics import shape_chamfer


def score(mesh, target, *, item_chamfer=True):
    pred, ref = (load_mesh(path) for path in (mesh, target))
    if pred is None or ref is None:
        return {"f1_strict": 0., "f1_yaw4": 0., "f1_cube24": 0., "official_chamfer": None,
                "target_available": ref is not None}
    row = compare(pred, ref, ("strict", "yaw4", "cube24"))
    if not item_chamfer:
        return dict(row, target_available=True)
    rng = np.random.default_rng(0)
    n = 8192
    truth = shape_chamfer.load_mesh_points(Path(target), n, rng)
    guess = shape_chamfer.load_mesh_points(Path(mesh), n, rng)
    if truth is None or guess is None:
        row["official_chamfer"] = None
    else:
        truth, guess = map(shape_chamfer.normalize_unit_sphere, (truth, guess))
        _, row["official_chamfer"], row["official_yaw"], _ = shape_chamfer.chamfer_with_yaw(truth, guess)
    return dict(row, target_available=True)


def group_chamfer(out, mode, rows, targets, *, historical_cohorts=False):
    """Use one upstream sampling stream, or restart it for each historical release cohort."""
    from tempfile import TemporaryDirectory
    from .dataset import ADDED
    from .encoders import run_metric

    cohorts = [rows]
    if historical_cohorts:
        pilot = {"Beetle", "Pillow"}
        cohorts = [[row for row in rows if row["item"].removesuffix("_seed0") in names]
                   for names in (set(target.removesuffix("_seed0") for target in targets) - ADDED,
                                 pilot, ADDED - pilot)]
    for cohort in cohorts:
        if not cohort:
            continue
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = root / "results" / "evaluation"
            data = root / "data"
            for row in cohort:
                item = row["item"]
                mesh = out / "items" / item / mode / "mesh.glb"
                for parent, source in ((group, mesh), (data, targets[item])):
                    link = parent / item / "glb" / f"{item}.glb"
                    link.parent.mkdir(parents=True)
                    if source.exists():
                        link.symlink_to(source.resolve())
            result = run_metric("shape_chamfer", group, data, "shape_chamfer", [])
            scores = {r["instance"]: r for r in result["per_instance"]}
            for row in cohort:
                record = scores[row["item"]]
                row.update(official_chamfer=record["cd_yawmin"], official_yaw=record["yaw_argmin"])
