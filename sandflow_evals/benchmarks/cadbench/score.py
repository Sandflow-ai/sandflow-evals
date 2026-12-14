"""Score programs and mesh exports against the same CADBench targets.

The official pass uses prewarmed single-threaded workers. Initialization is
outside the per-item 30 s limit. The geometry pass uses the configured worker
count and computes both strict and rigid alignment variants of F-Score@2%
without a scoring time limit.
"""
import json
import math
import time

from .sample import items

METRICS = ("Aligned IoU", "Aligned Surface IoU", "Aligned Chamfer Distance",
           "token_count", "total_operations")
SPECIALISTS = {"cadrille_ourimages": "r", "cadevolve_ourimages": "result"}
TRACKS = ("singleview", "multiview")
LIMIT = 30.   # published per-item limit; a slower success counts as a timeout
HARD = 120.   # kill switch, so the report can show what the limit costs


def published(upstream, draw, *, model_name=None, modality=None, families=None):
    root = upstream / "tested_models"
    tracks = [(p.parent.name, p.name, p / "r1") for t in TRACKS for p in sorted(root.glob(f"*/{t}"))
              if (p / "r1").is_dir()]
    tracks.extend((model, "singleview", root / model / "r1") for model in SPECIALISTS)
    for model, track, path in tracks:
        if (model_name and model != model_name) or (modality and track != modality):
            continue
        for family, labels in items(draw).items():
            if families and family not in families:
                continue
            programs = {}
            with (path / f"{family}.jsonl").open() as stream:
                for line in stream:
                    if line.strip():
                        row = json.loads(line.strip().rstrip(","))
                        if row["file_id"] in labels:
                            programs[row["file_id"]] = row["generated"] or ""
            logs = json.loads((path / f"{family}_results/{family}_logs.json").read_text())
            references = {row["file_id"]: row for row in logs}
            variable = SPECIALISTS.get(model, "solid" if model == "cadcoder" else "result")
            assert programs.keys() == labels.keys() <= references.keys()
            for item, label in labels.items():
                ref = references[item]
                assert (ref["label"] or "all") == label
                yield dict(family=family, file_id=item, label=label, model=model, track=track,
                           variable=variable, program=programs[item],
                           published={key: ref[key] for key in ("status", *METRICS)})


def failure(code, details, status=0):
    from sandflow_evals.vendor.cadbench.Eval.code_metrics import compute_code_metrics

    return {"Aligned IoU": 0., "Aligned Surface IoU": 0., "Aligned Chamfer Distance": None,
            "status": status, "details": details, **compute_code_metrics(code)}


def save_raw_mesh(mesh, path):
    import numpy as np

    staging = path.with_suffix(".writing.npz")
    np.savez(staging, vertices=mesh.vertices, faces=mesh.faces)
    staging.replace(path)


def warm_worker():
    # Upstream forks from a parent that imported the evaluator. First calls (OCC export,
    # alpha wrap, torch) are run here too, so the item clock only covers the item.
    import resource
    import manifold3d  # noqa: F401  the official IoU is a trimesh boolean; without it, it silently returns 0
    import torch
    import trimesh
    from sandflow_evals.vendor.cadbench.Eval._main import perform_evaluation

    # A runaway program fails alone instead of starving the node (baseline ~9 GB virtual).
    resource.setrlimit(resource.RLIMIT_AS, (32 << 30, 32 << 30))
    torch.set_num_threads(1)
    perform_evaluation("import cadquery as cq\nresult = cq.Workplane().box(1, 2, 3)",
                       trimesh.creation.box((1, 2, 3)), "result")


def official(job, target_path, mesh_path):
    import manifold3d  # noqa: F401  upstream returns zero without this Boolean backend
    import numpy as np
    import open3d as o3d
    import trimesh
    from sandflow_evals.vendor.cadbench.Eval._main import perform_evaluation
    start = time.monotonic()
    np.random.seed(0)
    o3d.utility.random.seed(0)
    program = job["program"]
    if not job["execution"]["exec"]:
        return dict(exec=0, official_s=time.monotonic() - start,
                    **failure(program, job["execution"]["error"], status=job["execution"].get("status", 0)))
    else:
        with np.load(mesh_path) as geometry:
            mesh = trimesh.Trimesh(geometry["vertices"], geometry["faces"], process=False)
    exec_s = time.monotonic() - start
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
        return dict(exec=0, official_s=time.monotonic() - start, **failure(program, "Empty mesh"))
    target = trimesh.load_mesh(target_path)
    result = perform_evaluation(program, target, generated_mesh=mesh)
    return dict(exec=1, watertight=bool(mesh.is_watertight), exec_s=exec_s,
                official_s=time.monotonic() - start, **result)


def rigid(target_path, mesh_path):
    import numpy as np
    import trimesh
    from sandflow_evals.metrics.rigid import compare

    start = time.monotonic()
    meshes = []
    for path in (mesh_path, target_path):
        with np.load(path) as geometry:
            meshes.append(trimesh.Trimesh(geometry["vertices"], geometry["faces"], process=False))
    result = compare(*meshes)
    return dict(f1_rigid=result["f1_cube24"], f1_strict=result["f1_strict"],
                rigid_s=time.monotonic() - start)


def save(row, destination):
    for record in (row, row.get("published", {})):
        for key, value in record.items():
            if isinstance(value, float) and not math.isfinite(value):
                record[key] = None
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(destination)


def execute(program, directory, variable, execution, single_namespace):
    from pathlib import Path
    import subprocess
    from tempfile import TemporaryDirectory
    import trimesh

    from sandflow_evals.execute import sandbox
    from sandflow_evals.execute.blender import export

    start = time.monotonic()
    mesh = directory / "mesh.glb"
    raw = directory / "mesh.npz"
    receipt = directory / "execution.json"
    if single_namespace:
        receipt = directory / "execution-single-namespace.json"
        raw = directory / "mesh-single-namespace.npz"
        mesh = directory / "mesh-single-namespace.glb"
    if receipt.exists():
        result = json.loads(receipt.read_text())
    elif execution == "sand3d":
        result = export(directory / "program.py", mesh, kind="sand3d", soft=True, receipt=receipt.name)
    else:
        script = sandbox.PACKAGE / "execute/cadquery_worker.py"
        arguments = [variable]
        if single_namespace:
            arguments.append("--single-namespace")
        with TemporaryDirectory() as temp:
            stage = Path(temp)
            (stage / "program.py").write_text(program)
            try:
                proc = sandbox.run(script, stage, arguments, timeout=HARD, data_gb=12)
            except subprocess.TimeoutExpired:
                result = {"exec": 0, "status": 2, "error": "Execution exceeded hard timeout"}
            else:
                log = sandbox.artifact(stage / "execution.json")
                result = json.loads(log) if log else {
                    "error": (proc.stderr or proc.stdout)[-2000:]}
                arrays = sandbox.artifact(stage / "raw.npz")
                glb = sandbox.artifact(stage / "mesh.glb")
                result["exec"] = int(result["error"] is None and bool(arrays) and bool(glb))
                if result["exec"]:
                    raw.write_bytes(arrays)
                    mesh.write_bytes(glb)
            result.setdefault("latency_s", time.monotonic() - start)
            save(result, receipt)
    if result["exec"] and execution == "sand3d":
        model = trimesh.load_scene(mesh, process=False).to_mesh()
        model.vertices = model.vertices[:, [0, 2, 1]] * [1, -1, 1]
        save_raw_mesh(trimesh.Trimesh(model.vertices.astype("float32"), model.faces), raw)
    return result, raw


def evaluate(request):
    program, target, result, raw = request
    return official({"program": program, "execution": result}, target, raw)


def rigid_files(paths):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import trimesh

    target, raw = paths
    with TemporaryDirectory() as temp:
        target_arrays = Path(temp) / "target.npz"
        save_raw_mesh(trimesh.load_mesh(target), target_arrays)
        return rigid(target_arrays, raw)


def finish(outcome, result, raw, target, rigid_score):
    if isinstance(outcome["status"], str):
        outcome["status"] = 0
    worker = result.get("latency_source") == "worker"
    if result["exec"] and (not worker or result.get("latency_s") is None):
        raise ValueError("Missing or unaudited worker clock")
    outcome["vsr_30"] = int(worker and outcome["status"] == 1 and outcome["official_s"] + result["latency_s"] <= LIMIT)
    outcome["vsr_120"] = int(worker and outcome["status"] == 1 and outcome["official_s"] + result["latency_s"] <= HARD)
    for limit in (30, 120):
        outcome[f"iou_{limit}"] = outcome["Aligned IoU"] if outcome[f"vsr_{limit}"] else 0.
    outcome["f1_rigid"], outcome["f1_strict"] = 0., 0.
    if outcome["exec"] and rigid_score:
        outcome.update(rigid_files((target, raw)))
    return outcome


def run_item(program, directory, target, *, variable="result", execution=None, official_error=None,
             rigid_score=True, single_namespace=False, corrected=False):
    if corrected and not single_namespace:
        return score_many([(program, directory, target, variable, execution)], workers=1,
                          rigid_score=rigid_score, official_error=official_error)[0]
    result, raw = execute(program, directory, variable, execution, single_namespace)
    if official_error is None:
        outcome = official({"program": program, "execution": result}, target, raw)
    else:
        # Match the upstream worker-error result and score the surviving mesh separately.
        outcome = dict(exec=result["exec"], official_s=0., **failure(program, official_error))
    return finish(outcome, result, raw, target, rigid_score)


def score_many(jobs, workers, corrected=True, *, exec_workers=2, rigid_score=True, official_error=None):
    """Time only official evaluation in warm workers. Score surviving meshes outside the deadline."""
    from concurrent.futures import ThreadPoolExecutor
    from pebble import ProcessExpired, ProcessPool
    from .corrected import classify

    def stage(job, single):
        program, directory, target, variable, kind = job
        result, raw = execute(program, directory, variable, kind, single)
        return program, target, result, raw

    def pass_once(pool, jobs, single):
        stage_workers = exec_workers if any(job[4] == "sand3d" for job in jobs) else workers
        with ThreadPoolExecutor(stage_workers) as staging:
            requests = list(staging.map(lambda job: stage(job, single), jobs))
        error = None if single else official_error
        futures = [pool.schedule(evaluate, (request,), timeout=HARD) if error is None else None
                   for request in requests]
        outcomes = []
        for (program, target, result, raw), future in zip(requests, futures, strict=True):
            try:
                if future is None:
                    outcome = dict(exec=result["exec"], official_s=0., **failure(program, error))
                else:
                    outcome = future.result()
            except (TimeoutError, ProcessExpired) as exc:
                timed_out = isinstance(exc, TimeoutError)
                outcome = dict(exec=result["exec"], official_s=HARD if timed_out else 0.,
                               **failure(program, str(exc), status=2 if timed_out else 0))
            outcomes.append(finish(outcome, result, raw, target, False))
        # Keep rigid geometry work outside every official worker clock.
        indices = [i for i, row in enumerate(outcomes) if rigid_score and row["exec"]]
        meshes = [(requests[i][1], requests[i][3]) for i in indices]
        if meshes:
            with ProcessPool(max_workers=workers) as geometry:
                for i, metrics in zip(indices, geometry.map(rigid_files, meshes).result(), strict=True):
                    outcomes[i].update(metrics)
        return outcomes

    jobs = list(jobs)
    with ProcessPool(max_workers=workers, max_tasks=100, initializer=warm_worker) as pool:
        rows = list(pass_once(pool, jobs, False))
        if corrected:
            indices = [i for i, (row, job) in enumerate(zip(rows, jobs, strict=True))
                       if job[4] != "sand3d" and classify(row, job[0], job[3]) == "scope"]
            replay = dict(zip(indices, pass_once(pool, [jobs[i] for i in indices], True), strict=True))
            for i, row in enumerate(rows):
                for key in ("exec", "vsr_30", "iou_30", "f1_rigid"):
                    row["corrected_" + key] = replay.get(i, row)[key]
    return rows
