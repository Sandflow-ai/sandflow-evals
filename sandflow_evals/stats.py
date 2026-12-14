"""Paired bootstrap confidence intervals over matched items."""
import zlib

import numpy as np

from .report import MEDIANS


def seed(system, field, k=0):
    return zlib.crc32(f"{system}{field}{k}".encode())


def paired(candidate, reference, system, field, k=0):
    left, right = candidate[field].sort_index(), reference[field].sort_index()
    if not left.index.is_unique or not left.index.equals(right.index):
        raise ValueError("Paired runs must cover the same items")
    delta = (left.astype(float) - right.astype(float)).dropna().to_numpy()
    if len(delta) < 10:
        return dict(delta=None, low=None, high=None, n=len(delta), mark="")
    statistic, count = (np.median, 20_000) if field in MEDIANS else (np.mean, 100_000)
    low, high = bootstrap(delta, seed(system, field, k), statistic, count)
    direction = -1 if field == "official_chamfer" else 1
    mark = "▲" if min(low * direction, high * direction) > 0 else "▼" if max(low * direction, high * direction) < 0 else ""
    return dict(delta=float(statistic(delta)), low=float(low), high=float(high), n=len(delta), mark=mark)


def stable_pair(candidate, reference, system, field):
    results = [paired(candidate, reference, system, field, k) for k in range(20)]
    marks = {result["mark"] for result in results}
    return dict(results[0], mark=results[0]["mark"] if len(marks) == 1 else "", borderline=len(marks) > 1)


def compare(runs, reference):
    from .report import load, table_cells

    baseline, ref = load(reference)
    for directory in runs:
        meta, candidate = load(directory)
        if any(meta[key] != baseline[key] for key in ("benchmark", "modality")):
            raise ValueError("Comparison requires the same benchmark and modality")
        name = meta.get("system") or meta["source"].partition(":")[2]
        effects = {field: stable_pair(candidate, ref, name, field) for field in candidate}
        marks = {field: "†" if result["borderline"] else result["mark"] for field, result in effects.items()}
        official = load(directory, corrected=False)[1] if meta["benchmark"] == "cadbench" else None
        for field, cell in table_cells(candidate, marks, official).items():
            print(f"{name}\t{field}\t{cell}")
        if any(result["borderline"] for result in effects.values()):
            print("† Borderline: significance varies across bootstrap seeds.")


def bootstrap(delta, seed, statistic=np.mean, count=100_000):
    """Bootstrap the statistic of paired differences with bounded memory."""
    rng = np.random.default_rng(seed)
    draws = []
    for start in range(0, count, 100):
        indices = rng.integers(0, len(delta), size=(min(100, count - start), len(delta)))
        draws.extend(statistic(delta[indices], axis=1))
    return np.percentile(draws, [2.5, 97.5])
