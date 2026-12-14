"""Pinned 3DCodeBench tasks and published responses."""
import ast
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError

REV = "b9ebb354234efcec00573e31917a07fe11603742"
SUBSET = Path(__file__).resolve().parents[2] / "data/bench-3dcodebench-184.json"
VIEWS = [f"Image_{n:03}.png" for n in (5, 15, 25, 35)]
TRACKS = {"text": "text_to_3D", "official": "image_to_3D"}


def download(path):
    return Path(hf_hub_download("YipengGao/3DCodeBench", path, repo_type="dataset", revision=REV))


NO_TARGET = frozenset({"ElkhornCoral", "FanCoral"})


def categories(size=184):
    if size not in (184, 212):
        raise ValueError(size)
    source = SUBSET.with_name(f"bench-3dcodebench-{size}.json")
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == source.with_suffix(".sha256").read_text().split()[0]
    return json.loads(raw)


ADDED = categories(212).keys() - categories(184).keys()


def verify_target(item, path):
    """Check the reference bytes against the archived seed0 target manifest."""
    manifest = SUBSET.with_name("bench-3dcodebench-targets.sha256")
    hashes = dict(line.split()[::-1] for line in manifest.read_text().splitlines())
    expected = hashes.get(f"{item}/target.glb")
    if expected is None:
        print(f"{item}: unverified (Blender-exported reference)")
        return False
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Reference digest mismatch for {item}: {actual}")
    return True


def published(modality=None):
    import pyarrow.parquet as pq

    for mode, track in TRACKS.items():
        if modality and mode != modality:
            continue
        path = download(f"3DCodeBench_ModelLogs/data/{track}.parquet")
        for row in pq.ParquetFile(path).iter_batches(columns=["model", "factory", "instance", "code"]):
            for sample in row.to_pylist():
                yield dict(sample, modality=mode)


def cases(modality, cache, selected=None):
    from sandflow_evals.execute.blender import export, run_blender

    for category in sorted(categories(212).keys() - NO_TARGET) if selected is None else selected:
        instance = category + "_seed0"
        description = download(f"3DCodeBench/{instance}/prompt_description.txt").read_text().strip()
        source = download(f"3DCodeBench/{instance}/{instance}.py")
        work = cache / instance
        work.mkdir(parents=True, exist_ok=True)
        if modality == "official":
            images = [download(f"3DCodeBench_ModelLogs/inputs/{instance}/images/{view}") for view in VIEWS]
        elif modality == "orbit":
            orbit = work / "orbit"
            orbit.mkdir(exist_ok=True)
            original = download(f"3DCodeData/{category}_000/{category}_000_geo.glb")
            target = work / "orbit-target.glb"
            if not target.exists():
                target.write_bytes(original.read_bytes())
            renderer = Path(__file__).resolve().parents[2] / "inputs/cycles_sheets.py"
            if not (orbit / "record.json").exists():
                run_blender(renderer, work, target.name, orbit.name,
                            "--bench", "--lines", "orbit", "--cpu", timeout=1200,
                            python=os.environ.get("CYCLES_PYTHON")).check_returncode()
            images = sorted(path for path in orbit.glob("orbit-*.png") if not path.stem.endswith("-mask"))
            if len(images) != 4:
                raise ValueError(f"{instance}: expected four orbit views, found {len(images)}")
            yield instance, description, images, target
            continue
        else:
            images = []
        target = work / "target.glb"
        if not target.exists() and not (work / "target_error.json").exists():
            asset = f"3DCodeData/{category}_000/{category}_000_geo"
            try:
                original = download(asset + ".py")
                if ast.dump(ast.parse(source.read_bytes())) == ast.dump(ast.parse(original.read_bytes())):
                    target.write_bytes(download(asset + ".glb").read_bytes())
            except RemoteEntryNotFoundError:
                pass
            if not target.exists():
                program = work / "target.py"
                program.write_bytes(source.read_bytes())
                export(program, target, timeout=1200, receipt="target_error.json")
        yield instance, description, images, target
