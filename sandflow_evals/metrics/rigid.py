"""Strict and rigid surface comparison for archived or newly generated meshes."""

import numpy as np

from . import geometry as M


def icp_align_yaw(pred_pts, target_pts, n_fit=8192, seed=M.SEED, max_iter=40):
    """geometry.icp_align with 4 quarter turns about the vertical (glTF Y) as seeds instead of 24."""
    from trimesh import registration
    rng = np.random.default_rng(seed)
    a, b = np.asarray(pred_pts, float), np.asarray(target_pts, float)
    fa = a[rng.choice(len(a), min(n_fit, len(a)), replace=False)]
    fb = b[rng.choice(len(b), min(n_fit, len(b)), replace=False)]
    best = None
    for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        init = np.eye(4)
        init[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        try:
            T, _, _ = registration.icp(fa, fb, initial=init, max_iterations=max_iter, scale=False, reflection=False)
        except Exception:
            continue
        moved = registration.transform_points(fa, T)
        cost = float(M._nn_distances(moved, fb).mean() + M._nn_distances(fb, moved).mean())
        if best is None or cost < best[1]:
            best = (T, cost)
    return registration.transform_points(a, best[0]), best[0]


ALIGN = {"strict": lambda p, t: p, "yaw4": lambda p, t: icp_align_yaw(p, t)[0], "cube24": lambda p, t: M.icp_align(p, t)[0]}


def compare(prediction, target, alignments=("strict", "cube24")):
    """Report F1 and Chamfer from the same samples for each alignment."""
    if prediction is None or target is None:
        return {}
    pred, truth = (M.sample_surface(M.normalize(mesh)[0]) for mesh in (prediction, target))
    scores = {}
    for key in alignments:
        row = M.surface_metrics(ALIGN[key](pred, truth), truth, taus=(M.TAU,))
        scores[f"f1_{key}"], scores[f"chamfer_{key}"] = row["f1"], row["chamfer"]
    return scores
