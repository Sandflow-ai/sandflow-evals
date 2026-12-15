"""Fetch the released Sand3D-Bench inputs from Hugging Face into a local input archive.

The dataset holds the exact released inputs, one row per item: the four views, the target GLB and the
render receipt. Only the row groups holding the requested items are read. Every file is checked against
the packaged manifest before it is written, in the archive layout that `mode.orbit` reads.
"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .render import TARGET, VIEWS
from .sample import read_sample

REPO = "Sandflow/sand3d-bench"
REVISION = "d9464d466a657dcda854e4bc62f031a5361108d9"  # tag v7 (rows byte for byte those of v1)
VIEW_COLUMNS = tuple(f"view_{int(name[5:-4]):03d}" for name in VIEWS)
SOURCE = {"source_dataset": "repo", "source_revision": "revision", "usda_path": "usda_path",
          "usda_sha256": "usda_sha256", "label": "label"}


def filesystem(revision, root):
    if root is None:
        from huggingface_hub import HfFileSystem

        return HfFileSystem(), f"datasets/{REPO}@{revision}"
    from fsspec.implementations.local import LocalFileSystem

    return LocalFileSystem(), Path(root).resolve().as_posix()


def candidate_groups(metadata, ids):
    """Row groups whose item_id range can hold one of `ids` (all groups when statistics are missing)."""
    column = metadata.schema.names.index("item_id")
    for group in range(metadata.num_row_groups):
        stats = metadata.row_group(group).column(column).statistics
        if stats is None or not stats.has_min_max or any(stats.min <= item <= stats.max for item in ids):
            yield group


def read_rows(fs, base, ids):
    import pyarrow.parquet as pq

    for path in sorted(fs.glob(f"{base}/data/*.parquet")):
        with fs.open(path, "rb") as stream:
            parquet = pq.ParquetFile(stream)
            for group in candidate_groups(parquet.metadata, ids):
                for row in parquet.read_row_group(group).to_pylist():
                    if row["item_id"] in ids:
                        yield row


def digest(data):
    return sha256(data).hexdigest()


def item_files(row, expected):
    """The files of one dataset row, checked against the manifest entry of the item."""
    item = expected["id"]
    if any(row[column] != expected[key] for column, key in SOURCE.items()):
        raise ValueError(f"Dataset provenance differs from the manifest: {item}")
    files = {name: row[column]["bytes"] for column, name in zip(VIEW_COLUMNS, VIEWS, strict=True)}
    files[TARGET] = row["target_glb"]
    for name, data in files.items():
        if digest(data) != expected["files_sha256"][name]:
            raise ValueError(f"Dataset SHA-256 differs from the manifest: {item}/{name}")
    receipt = row["receipt"].encode()
    stats = json.loads(receipt)
    if (stats["id"] != item or stats["files_sha256"] != expected["files_sha256"]
            or stats["recipe_sha256"] != expected["recipe_sha256"] or stats["usda_sha256"] != expected["usda_sha256"]):
        raise ValueError(f"Dataset receipt differs from the manifest: {item}")
    files["receipt.json"] = receipt
    return files


def write_item(cache, files, item):
    directory = cache / "items" / item
    if directory.exists():
        if all((directory / name).is_file() and (directory / name).read_bytes() == data
               for name, data in files.items()):
            return
        raise ValueError(f"{directory} holds other inputs: pass it with --cache, or remove it")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        stage = Path(temporary) / "item"
        stage.mkdir()
        for name, data in files.items():
            (stage / name).write_bytes(data)
        stage.rename(directory)


def materialize(cache, selected, limit, *, revision=REVISION, root=None):
    """Write the requested items of the dataset at `revision` (or of a local copy at `root`) into `cache`.

    Returns the requested IDs. Items already listed in the archive are not fetched again.
    """
    from .mode import FROZEN_RECIPE_SHA256

    frozen = {row["id"]: row for row in read_sample()}
    unknown = set(selected or ()) - frozen.keys()
    if unknown:
        raise ValueError(f"Unknown Sand3D-Bench IDs: {sorted(unknown)}")
    wanted = sorted(set(selected) if selected else frozen)[:limit]
    sample = cache / "sample.json"
    entries = {row["id"]: row for row in json.loads(sample.read_text())["items"]} if sample.is_file() else {}
    todo = {item for item in wanted if item not in entries}
    if not todo:
        return wanted
    fs, base = filesystem(revision, root)
    recipe = fs.cat_file(f"{base}/recipe.json")
    if digest(recipe) != FROZEN_RECIPE_SHA256:
        raise ValueError("Dataset recipe differs from the frozen recipe")
    cache.mkdir(parents=True, exist_ok=True)
    recipe_path = cache / "recipe.json"
    if recipe_path.is_file() and recipe_path.read_bytes() != recipe:
        raise ValueError(f"{recipe_path} holds another recipe")
    recipe_path.write_bytes(recipe)
    for row in read_rows(fs, base, todo):
        item = row["item_id"]
        if item in entries:
            raise ValueError(f"Duplicate dataset row: {item}")
        write_item(cache, item_files(row, frozen[item]), item)
        entries[item] = frozen[item]
    missing = todo - entries.keys()
    if missing:
        raise ValueError(f"IDs absent from {REPO}@{revision}: {', '.join(sorted(missing))}")
    staged = sample.with_name(sample.name + ".tmp")
    staged.write_text(json.dumps({"seed": 0, "items": [entries[item] for item in sorted(entries)]}, indent=2))
    staged.replace(sample)
    return wanted

