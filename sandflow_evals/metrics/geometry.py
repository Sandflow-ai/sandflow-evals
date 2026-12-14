"""Deterministic surface metrics for triangle meshes."""

import math
from pathlib import Path

import numpy as np
import trimesh

SEED = 0


N_POINTS = 100_000  # Surface samples per mesh.


TAU = 0.02  # Default F-score threshold in unit-cube edge lengths.


TAUS = (0.01, 0.02, 0.05, 0.1)


def load_mesh(path, merge=True):
    """Load an OBJ, GLB, glTF, PLY, or STL mesh.

    Scene geometries are combined with their node transforms applied.
    Return None for missing, unreadable, empty, or faceless files."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        loaded = trimesh.load(str(path), force="scene" if merge else None,
                              process=False)
    except Exception:
        return None
    if isinstance(loaded, trimesh.Scene):
        if len(loaded.geometry) == 0:
            return None
        mesh = loaded.to_mesh() if hasattr(loaded, "to_mesh") else \
            trimesh.util.concatenate(tuple(loaded.dump()))
    else:
        mesh = loaded
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        return None
    return mesh


def normalize(mesh, mode="bbox", transform=None):
    """Center on the bounding box and scale the mesh.

    Divide by the longest box edge for ``bbox``, the box diagonal for ``diag``,
    or half the diagonal for ``sphere``. A supplied ``transform`` is reused as is.
    Return ``(normalized_mesh, (center, scale))``."""
    mesh = mesh.copy()
    if transform is not None:
        center, scale = transform
    else:
        bmin, bmax = mesh.bounds
        center = (bmin + bmax) / 2.0
        extents = bmax - bmin
        if mode == "bbox":
            scale = float(extents.max())
        elif mode == "diag":
            scale = float(np.linalg.norm(extents))
        elif mode == "sphere":
            scale = float(np.linalg.norm(extents) / 2.0)
        else:
            raise ValueError(f"Unknown normalization mode: {mode!r}")
        if scale <= 0 or not math.isfinite(scale):
            scale = 1.0
    mesh.apply_translation(-np.asarray(center, dtype=float))
    mesh.apply_scale(1.0 / scale)
    return mesh, (np.asarray(center, dtype=float), float(scale))


def normalize_pair(pred, target, mode="bbox", shared=False):
    """Normalize both meshes independently or in the target's frame.

    Independent normalization removes translation and scale. With
    ``shared=True``, applying the target transform to both preserves relative
    size and position."""
    target_n, tr = normalize(target, mode=mode)
    pred_n, _ = normalize(pred, mode=mode, transform=tr if shared else None)
    return pred_n, target_n


def sample_surface(mesh, n=N_POINTS, seed=SEED):
    """Sample ``n`` surface points by triangle area using a fixed seed."""
    pts, _ = trimesh.sample.sample_surface(mesh, int(n), seed=int(seed))
    return np.asarray(pts, dtype=np.float64)


def _nn_distances(a, b, block_size=4096):
    """Return the distance from each point in ``a`` to its nearest neighbor in ``b``.

    Prefer SciPy's KD-tree, then blockwise PyTorch or NumPy. PyTorch uses
    float64 and direct distances to avoid cancellation near zero."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    try:
        from scipy.spatial import cKDTree
        return cKDTree(b).query(a, k=1, workers=-1)[0]
    except Exception:
        pass
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ta = torch.from_numpy(a).to(dev, torch.float64)
        tb = torch.from_numpy(b).to(dev, torch.float64)
        out = []
        for i in range(0, len(ta), block_size):
            d = torch.cdist(ta[i:i + block_size], tb,
                            compute_mode="donot_use_mm_for_euclid_dist")
            out.append(d.min(dim=1).values.cpu())
        return torch.cat(out).numpy().astype(np.float64)
    except Exception:
        pass
    out = np.empty(len(a))
    for i in range(0, len(a), block_size):
        d = np.linalg.norm(a[i:i + block_size, None, :] - b[None, :, :], axis=2)
        out[i:i + block_size] = d.min(axis=1)
    return out


def surface_metrics(pred_pts, target_pts, taus=TAUS, quantiles=False):
    """Compute surface metrics from the two directed nearest-neighbor distances.

    Chamfer sums the two directional means of L2 distances. Squared Chamfer
    applies the same reduction to squared distances. Accuracy is the
    prediction-to-target mean, and completeness is the target-to-prediction mean.
    Hausdorff takes the larger directional maximum and its p95 variant takes
    the larger directional 95th percentile. F1 combines precision and recall
    at each threshold. Distances use the input coordinates' units."""
    d_pc = _nn_distances(pred_pts, target_pts)
    d_cp = _nn_distances(target_pts, pred_pts)

    out = {
        "chamfer": float(d_pc.mean() + d_cp.mean()),
        "chamfer_sq": float((d_pc ** 2).mean() + (d_cp ** 2).mean()),
        "accuracy": float(d_pc.mean()),
        "completeness": float(d_cp.mean()),
        "hausdorff": float(max(d_pc.max(), d_cp.max())),
        "hausdorff_p95": float(max(np.percentile(d_pc, 95), np.percentile(d_cp, 95))),
        "chamfer_convention": "Sum of the two mean Euclidean distances",
    }
    # These Chamfer variants reuse the same distances.
    out["chamfer_variants"] = {
        "sum_l2": out["chamfer"],
        "mean_l2": out["chamfer"] / 2,
        "sum_squared": out["chamfer_sq"],
        "mean_squared": out["chamfer_sq"] / 2,
    }
    if quantiles:
        # Store rounded percentiles of both directional distance distributions.
        percentiles = list(range(0, 101))
        out["d_pred_q"] = [round(float(v), 6) for v in np.percentile(d_pc, percentiles)]
        out["d_target_q"] = [round(float(v), 6) for v in np.percentile(d_cp, percentiles)]
        out["quantile_grid"] = "percentiles 0..100"
        out["n_points"] = int(len(d_pc))
    for tau in taus:
        p = float((d_pc < tau).mean())
        r = float((d_cp < tau).mean())
        f = 0.0 if (p + r) == 0 else 2 * p * r / (p + r)
        out[f"precision@{tau}"] = p
        out[f"recall@{tau}"] = r
        out[f"f1@{tau}"] = f
    # None when `taus` leaves TAU out: `f_score(tau=0.01)` only asks for 0.01.
    out["f1"] = out.get(f"f1@{TAU}")
    out["tau"] = TAU
    return out


def icp_align(pred_pts, target_pts, n_fit=8192, seed=SEED, max_iter=40,
              max_initializations=None, return_transform=False):
    """Align the prediction to the target by rotation and translation.

    Fit on up to ``n_fit`` points per cloud and apply the selected transform to
    the full prediction. The default tries all 24 proper cube rotations to
    reduce sensitivity to local minima. Limiting ``max_initializations``
    can change the result.

    Return ``(aligned_points, info)``, including the rotation angle in degrees
    when available."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(pred_pts, float), np.asarray(target_pts, float)
    fa = a[rng.choice(len(a), min(n_fit, len(a)), replace=False)]
    fb = b[rng.choice(len(b), min(n_fit, len(b)), replace=False)]

    from trimesh import registration, transformations

    inits = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for signs in ((1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1),
                      (1, -1, -1), (-1, 1, -1), (-1, -1, 1), (-1, -1, -1)):
            R = np.zeros((3, 3))
            for i, (p_, sg) in enumerate(zip(perm, signs)):
                R[i, p_] = sg
            if np.linalg.det(R) > 0:           # Proper rotations only.
                inits.append(R)

    if max_initializations is not None and max_initializations < len(inits):
        ga, gb = fa[:1500], fb[:1500]
        inits = sorted(inits,
                       key=lambda R: float(_nn_distances(ga @ R.T, gb).mean()))[:max_initializations]

    # Rank initializations by symmetric Chamfer on the fit samples.
    def _symmetric_cost(pts):
        return float(_nn_distances(pts, fb).mean() + _nn_distances(fb, pts).mean())

    best = None
    for R in inits:
        init = np.eye(4)
        init[:3, :3] = R
        try:
            M, _, _ = registration.icp(fa, fb, initial=init,
                                       max_iterations=max_iter,
                                       scale=False, reflection=False)
        except Exception:
            continue
        cost = _symmetric_cost(registration.transform_points(fa, M))
        if best is None or cost < best[1]:
            best = (M, cost)

    if best is None:
        return a, {"icp_ok": False, "angle_deg": None}

    M = best[0]
    aligned = registration.transform_points(a, M)
    try:
        angle = float(np.degrees(transformations.rotation_from_matrix(M)[0]))
    except Exception:
        angle = None
    return aligned, {**({"transform": M.tolist()} if return_transform else {}),
                     "icp_ok": True,
                     "angle_deg": abs(angle) if angle is not None else None,
                     "icp_cost": best[1],
                     "n_fit": int(len(fa)),
                     "n_initializations": len(inits)}


def f_score(pred, target, tau=TAU, n=N_POINTS, seed=SEED, mode="bbox", shared=False):
    """Return the geometric F-score at distance threshold ``tau``."""
    r = _pair_surface(pred, target, n, seed, mode, shared, taus=(tau,))
    return None if r is None else r[f"f1@{tau}"]


def _pair_surface(pred, target, n, seed, mode, shared, taus=TAUS):
    mp = pred if isinstance(pred, trimesh.Trimesh) else load_mesh(pred)
    mt = target if isinstance(target, trimesh.Trimesh) else load_mesh(target)
    if mp is None or mt is None:
        return None
    mp, mt = normalize_pair(mp, mt, mode=mode, shared=shared)
    return surface_metrics(sample_surface(mp, n, seed), sample_surface(mt, n, seed), taus)


def _one(key, pred, target, n, seed, mode, shared):
    r = _pair_surface(pred, target, n, seed, mode, shared)
    return None if r is None else r[key]
