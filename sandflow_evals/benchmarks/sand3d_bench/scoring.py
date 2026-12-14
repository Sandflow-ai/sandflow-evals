"""Score geometry and paired clay views on the frozen orbit."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .build import blender_module, download
from .render import VIEWS, digest, recipe_digest

METRICS = ("dinov3", "siglip2")


def encode(metric, paths, revision):
    from huggingface_hub import snapshot_download
    from sandflow_evals.vendor.code3d.metrics.image_similarity import ENCODERS, encode_images, load_encoder

    spec = ENCODERS[metric]
    snapshot = snapshot_download(spec["model_id"], revision=revision, allow_patterns=["*.json", "*.safetensors"],
                                 token=os.environ.get("HF_TOKEN"))
    model, processor, config = load_encoder(metric, snapshot, "cpu")
    features = encode_images(model, processor, config, paths, batch_size=8, device="cpu")
    return features.reshape(-1, len(VIEWS), features.shape[-1])


REVISIONS = {
    "dinov3": "ea8dc2863c51be0a264bab82070e3e8836b02d51",
    "siglip2": "cc24074f717b612951c2dead130904ab9b65a81e",
}


FAIL_TRUNCATED = {
    "openrouter:deepseek/deepseek-v4.1-flash",
    "openrouter:z-ai/glm-5.3-flash",
    "openrouter:mistralai/mistral-large-4-0",
    "openrouter:qwen/qwen3.8-27b",
    "openrouter:qwen/qwen4-35b-a3b",
}


def truncation_policy(source):
    return "fail" if source.lower() in FAIL_TRUNCATED else "execute"


def truncated(receipt):
    reasons = (receipt.get("finish"), receipt.get("finish_reason"), receipt.get("native_finish_reason"))
    return receipt.get("status") == "truncated" or any(
        str(reason).lower() in {"length", "max_tokens", "max_output_tokens"} for reason in reasons)


def geometry(path, target, kind, replay, truncation="execute"):
    from sandflow_evals.execute.blender import export
    from sandflow_evals.metrics.geometry import load_mesh
    from sandflow_evals.metrics.rigid import compare

    mesh = path / "mesh.glb"
    receipt = path / "execution.json"
    if replay or receipt.exists():
        result = json.loads(receipt.read_text())
    elif truncation == "fail" and truncated(json.loads((path / "generation.json").read_text())):
        result = {"exec": 0, "status": "skipped", "reason": "truncated"}
        receipt.write_text(json.dumps(result))
    else:
        result = export(path / "program.py", mesh, kind=kind)
    value = 0.
    status = "skipped"
    if result["exec"]:
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
        reference = load_mesh(target)
        if reference is None:
            raise ValueError(f"Missing target surface: {target}")
        prediction = load_mesh(mesh)
        status = "no_surface" if prediction is None else "pending"
        if prediction is not None:
            value = compare(prediction, reference, ("cube24",))["f1_cube24"]
    return result | {"f1_cube24": value, "render_status": status}


def reference_views(cache, row, receipt, version):
    # The receipt supplies the target framing used by the clay renderer.
    key = sha256(f"{version}:{row['usda_sha256']}:{digest(receipt)}".encode()).hexdigest()
    parent = cache / "clay-references" / row["id"]
    parent.mkdir(parents=True, exist_ok=True)
    views = parent / key
    with (parent / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if all((views / name).is_file() for name in (*VIEWS, "render.json")):
            return views
        with TemporaryDirectory(dir=parent) as temporary:
            stage = Path(temporary) / "views"
            asset = download(row, cache / "hf")
            blender_module("clay_render", asset, receipt, stage, "--reference")
            if not all((stage / name).is_file() for name in (*VIEWS, "render.json")):
                raise ValueError(f"Incomplete reference orbit for {row['id']}")
            if views.exists():
                shutil.rmtree(views)
            stage.rename(views)
    return views


def clay(out, cache, targets, rows, workers=2):
    import numpy as np
    from .sample import read_sample

    sample = {row["id"]: row for row in read_sample()}
    version = recipe_digest() + digest(Path(__file__).with_name("clay_render.py"))

    def render_pair(row):
        for metric in METRICS:
            row[metric] = 0.
            row[metric + "_views"] = None
        if row["render_status"] != "pending":
            return None
        item = row["item"]
        receipt = targets[item].with_name("receipt.json")
        directory = out / "items" / item / "orbit"
        prediction = directory / "prediction-clay"
        try:
            blender_module("clay_render", directory / "mesh.glb", receipt, prediction)
            reference = reference_views(cache, sample[item], receipt, version)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            row.update(render_status="error", render_error=str(exc))
            return None
        row["render_status"] = "ok"
        return [views / name for views in (reference, prediction) for name in VIEWS]

    paths = []
    successful = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row, pair in zip(rows, pool.map(render_pair, rows), strict=True):
            if pair is not None:
                paths.extend(pair)
                successful.append(row)
    if successful:
        for metric, revision in REVISIONS.items():
            features = encode(metric, paths, revision)
            scores = (features[::2] * features[1::2]).sum(dim=-1).numpy()
            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite paired similarity for {metric}")
            for row, values in zip(successful, scores.tolist(), strict=True):
                row[metric + "_views"] = values
                row[metric] = sum(values) / len(VIEWS)
