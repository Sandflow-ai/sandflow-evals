"""Offline checks of the released-input path: a local copy of the dataset stands in for the Hub."""
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

from fsspec.implementations.local import LocalFileSystem
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from sandflow_evals import cli
from sandflow_evals.benchmarks.sand3d_bench import hub, mode, sample
from sandflow_evals.benchmarks.sand3d_bench.render import TARGET, VIEWS

RECIPE = b'{"recipe": "fixture"}\n'


def digest(data):
    return sha256(data).hexdigest()


def files_of(item):
    return {**{name: f"{item}/{name}".encode() for name in VIEWS}, TARGET: f"{item}/glb".encode()}


@pytest.fixture
def released(tmp_path, monkeypatch):
    """Five manifest rows with synthetic files, published as a dataset copy with row groups of two items."""
    manifest = []
    for row in sample.read_sample()[:5]:
        files = files_of(row["id"])
        manifest.append(row | {"recipe_sha256": digest(RECIPE),
                               "files_sha256": {name: digest(data) for name, data in files.items()}})
    monkeypatch.setattr(hub, "read_sample", lambda: manifest)
    monkeypatch.setattr(mode, "read_sample", lambda: manifest)
    monkeypatch.setattr(mode, "FROZEN_RECIPE_SHA256", digest(RECIPE))
    records = []
    for row in manifest:
        files = files_of(row["id"])
        receipt = {key: row[key] for key in ("id", "usda_sha256", "files_sha256", "recipe_sha256")}
        record = dict(item_id=row["id"], label=row["label"], source_dataset=row["repo"],
                      source_revision=row["revision"], usda_path=row["usda_path"], usda_sha256=row["usda_sha256"],
                      target_glb=files[TARGET], receipt=json.dumps(receipt))
        for column, name in zip(hub.VIEW_COLUMNS, VIEWS, strict=True):
            record[column] = {"bytes": files[name], "path": f"{row['id']}/{name}"}
        records.append(record)
    root = tmp_path / "dataset"
    (root / "data").mkdir(parents=True)
    (root / "recipe.json").write_bytes(RECIPE)
    pq.write_table(pa.Table.from_pylist(records), root / "data/test-00000-of-00001.parquet", row_group_size=2)
    return SimpleNamespace(root=root, manifest=manifest, records=records)


def test_reads_only_the_requested_items(released, tmp_path):
    cache = tmp_path / "inputs"
    wanted = [released.manifest[3]["id"], released.manifest[0]["id"]]
    assert hub.materialize(cache, wanted, None, root=released.root) == sorted(wanted)
    assert sorted(p.name for p in (cache / "items").iterdir()) == sorted(wanted)
    cases = list(mode.orbit(cache, sorted(wanted), None))
    first = released.manifest[0]
    assert cases[0][0] == first["id"]
    assert cases[0][2] == [cache / "items" / first["id"] / name for name in VIEWS]
    assert cases[0][3].read_bytes() == files_of(first["id"])[TARGET]
    assert (cases[0].label, cases[0].header) == (first["label"], first["header"])
    assert json.loads((cache / "items" / first["id"] / "receipt.json").read_text())["id"] == first["id"]

    metadata = pq.ParquetFile(released.root / "data/test-00000-of-00001.parquet").metadata
    assert list(hub.candidate_groups(metadata, {released.manifest[3]["id"]})) == [1]


def test_listed_items_are_not_fetched_again(released, tmp_path, monkeypatch):
    cache = tmp_path / "inputs"
    hub.materialize(cache, None, 2, root=released.root)

    def offline(*args):
        raise AssertionError("fetched again")

    monkeypatch.setattr(hub, "filesystem", offline)
    assert hub.materialize(cache, None, 2) == [row["id"] for row in released.manifest[:2]]
    assert len(json.loads((cache / "sample.json").read_text())["items"]) == 2


@pytest.mark.parametrize("column", ["view_135", "target_glb", "receipt", "usda_sha256"])
def test_rejects_rows_that_differ_from_the_manifest(released, tmp_path, column):
    record = released.records[0]
    if column == "view_135":
        record[column] = {"bytes": b"tampered", "path": "x.png"}
    elif column == "receipt":
        record[column] = json.dumps(json.loads(record[column]) | {"recipe_sha256": "0" * 64})
    else:
        record[column] = b"tampered" if column == "target_glb" else "0" * 64
    pq.write_table(pa.Table.from_pylist(released.records), released.root / "data/test-00000-of-00001.parquet")
    cache = tmp_path / "inputs"
    with pytest.raises(ValueError, match="differs from the manifest"):
        hub.materialize(cache, [record["item_id"]], None, root=released.root)
    assert not (cache / "items" / record["item_id"]).exists()
    assert not (cache / "sample.json").exists()


def test_rejects_unknown_recipe_and_missing_items(released, tmp_path):
    with pytest.raises(ValueError, match="Unknown"):
        hub.materialize(tmp_path / "a", ["nature-unknown"], None, root=released.root)
    pq.write_table(pa.Table.from_pylist(released.records[1:]), released.root / "data/test-00000-of-00001.parquet")
    with pytest.raises(ValueError, match="absent"):
        hub.materialize(tmp_path / "b", None, 1, root=released.root)
    (released.root / "recipe.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="recipe"):
        hub.materialize(tmp_path / "c", None, 2, root=released.root)


def test_keeps_rebuilt_inputs_apart(released, tmp_path):
    cache = tmp_path / "inputs"
    item = released.manifest[0]["id"]
    (cache / "items" / item).mkdir(parents=True)
    (cache / "items" / item / "view-45.png").write_bytes(b"rendered on another device")
    with pytest.raises(ValueError, match="--cache"):
        hub.materialize(cache, [item], None, root=released.root)


def test_run_without_cache_reads_the_dataset(released, tmp_path, monkeypatch):
    from sandflow_evals.execute import blender

    monkeypatch.setattr(hub, "filesystem", lambda revision, root: (LocalFileSystem(), released.root.as_posix()))
    seen = []

    def generate(cases):
        for case in cases:
            seen.append(case)
            yield "pass", "prompt", {"finish_reason": "stop"}

    monkeypatch.setattr(blender, "export", lambda program, mesh, kind: {"exec": 0, "status": "ERR_EXEC"})
    monkeypatch.setattr(cli, "model_source", lambda *a, **kw: SimpleNamespace(
        revision="fixture", execution="blender", generate=generate))
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["sandflow-evals", "run", "sand3d-bench", "orbit", "--model", "openrouter:fixture",
                                      "--output", str(out), "--limit", "2"])
    cli.main()
    assert [case[0] for case in seen] == [row["id"] for row in released.manifest[:2]]
    assert seen[0][2][0] == out / "inputs/items" / seen[0][0] / VIEWS[0]
    assert pd.read_parquet(out / "scores.parquet").status.tolist() == ["ERR_EXEC"] * 2
