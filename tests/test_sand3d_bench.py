from collections import Counter
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from sandflow_evals import cli
from sandflow_evals.benchmarks.sand3d_bench import build, sample
from sandflow_evals.benchmarks.sand3d_bench.render import VIEWS, TARGET
from sandflow_evals.report import observations, table_cells


def test_frozen_population(monkeypatch, tmp_path):
    rows = sample.read_sample()
    assert len({r["id"] for r in rows}) == 600
    assert Counter(r["repo"].split("-")[-1] for r in rows) == dict(nature=300, objaverse=280, simready=20)
    assert sha256(sample.SAMPLE.read_bytes()).hexdigest() == sample.SAMPLE.with_suffix(".sha256").read_text().split()[0]
    path = tmp_path / "draw.json"
    path.with_suffix(".sha256").write_bytes(sample.SAMPLE.with_suffix(".sha256").read_bytes())
    path.write_text("{}")
    monkeypatch.setattr(sample, "SAMPLE", path)
    with pytest.raises(ValueError, match="SHA-256"):
        sample.read_sample()


def test_failed_outputs_score_zero():
    frame = pd.DataFrame(dict(item=["b", "a"], exec=[0, 1], f1_cube24=[1, .4],
                              dinov3=[1, .6], siglip2=[1, .8]))
    assert table_cells(observations(frame, "sand3d-bench")) == {
        "exec": "50.0 %", "f1_cube24": "0.200", "dinov3": "0.300", "siglip2": "0.400"}


@pytest.mark.parametrize(("options", "policy", "status"), [
    ([], "fail", "skipped"),
    (["--truncation", "execute"], "execute", "ERR_EXEC"),
])
def test_public_run(monkeypatch, tmp_path, options, policy, status):
    from sandflow_evals.execute import blender

    row = sample.read_sample()[0]
    def prepare(selected, cache, device):
        assert selected == row
        return tmp_path

    def generate(cases):
        case, = cases
        assert case[2] == [tmp_path / name for name in VIEWS]
        assert case[3] == tmp_path / TARGET
        assert case.header == row["header"]
        yield "pass", "test prompt", {"finish_reason": "length"}

    def export(program, mesh, kind):
        result = {"exec": 0, "status": "ERR_EXEC"}
        program.with_name("execution.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(build, "prepare", prepare)
    monkeypatch.setattr(blender, "export", export)
    monkeypatch.setattr(cli, "model_source", lambda *a, **kw: SimpleNamespace(
        revision="fixture", execution="blender", generate=generate))
    monkeypatch.setattr(sys, "argv", ["sandflow-evals", "run", "sand3d-bench", "orbit",
                                      "--model", "openrouter:qwen/qwen3.8-27b", "--output", str(tmp_path),
                                      "--cache", str(tmp_path / "rebuild"), "--limit", "1", *options])
    cli.main()
    result = pd.read_parquet(tmp_path / "scores.parquet").iloc[0]
    assert (result.dinov3, result.status) == (0., status)
    assert json.loads((tmp_path / "run.json").read_text())["truncation"] == policy


def test_faceless_geometry_and_render_failures_reach_parquet(tmp_path, monkeypatch):
    import subprocess
    import trimesh
    from sandflow_evals.benchmarks.sand3d_bench import scoring

    root = tmp_path / "run"
    sample_rows = sample.read_sample()[:3]
    targets, rows = {}, []
    for i, case in enumerate(sample_rows):
        item = case["id"]
        directory = root / "items" / item / "orbit"
        directory.mkdir(parents=True)
        mesh = directory / "mesh.glb"
        targets[item] = directory / TARGET
        if i == 0:
            trimesh.creation.box().export(targets[item])
            trimesh.points.PointCloud([[1, 1, 1]]).export(mesh)
            (directory / "execution.json").write_text('{"exec": 1, "status": "OK"}')
            result = scoring.geometry(directory, targets[item], "blender", replay=True)
            assert result["f1_cube24"] == 0
        else:
            result = {"exec": 1, "render_status": "pending", "f1_cube24": .5}
        rows.append(dict(result, item=item))

    def fail(module, mesh, *args):
        if mesh.parent.parent.name == sample_rows[1]["id"]:
            raise subprocess.TimeoutExpired(module, 1)
        raise subprocess.CalledProcessError(1, module)

    monkeypatch.setattr(scoring, "blender_module", fail)
    scoring.clay(root, tmp_path, targets, rows)
    cli.write_scores(root, rows)
    frame = pd.read_parquet(root / "scores.parquet")
    assert frame.exec.tolist() == [1, 1, 1]
    assert frame.render_status.tolist() == ["no_surface", "error", "error"]
    assert frame.f1_cube24.tolist() == [0, .5, .5]
    assert frame[["dinov3", "siglip2"]].eq(0).all().all()


def test_reference_cache_shared_and_atomic(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    from sandflow_evals.benchmarks.sand3d_bench import scoring

    row = sample.read_sample()[0]
    receipt = tmp_path / "receipt.json"
    receipt.write_text("{}")
    calls = []

    def render(module, asset, framing, dest, flag):
        calls.append(flag)
        dest.mkdir()
        for name in VIEWS:
            (dest / name).write_bytes(b"view")
        if len(calls) == 1:
            raise subprocess.CalledProcessError(1, module)
        (dest / "render.json").write_text("{}")

    monkeypatch.setattr(scoring, "download", lambda *args: receipt)
    monkeypatch.setattr(scoring, "blender_module", render)

    def reference():
        return scoring.reference_views(tmp_path, row, receipt, "v1")

    with pytest.raises(subprocess.CalledProcessError):
        reference()
    with ThreadPoolExecutor(2) as pool:
        runs = [pool.submit(reference) for _ in range(2)]
    assert runs[0].result() == runs[1].result()
    assert len(calls) == 2
    receipt.write_text('{"different":true}')
    assert reference() != runs[0].result()
    assert len(calls) == 3


@pytest.mark.parametrize("source,expected", [
    ("openrouter:z-ai/glm-5.3-flash", "fail"),
    ("openrouter:mistralai/mistral-large-4-0", "fail"),
    ("openrouter:qwen/qwen4-35b-a3b", "fail"),
    ("openrouter:deepseek/deepseek-v4.1-flash", "fail"),
    ("openrouter:qwen/qwen3.8-27b", "fail"),
    ("vllm-chat:Skywalker0410/CodingDINO", "execute"),
    ("hf:Sandflow/dust-research-v1-4b", "execute"),
])
def test_truncation_receipts(tmp_path, monkeypatch, source, expected):
    from sandflow_evals.benchmarks.sand3d_bench import scoring
    from sandflow_evals.execute import blender

    policy = scoring.truncation_policy(source)
    assert policy == expected
    (tmp_path / "generation.json").write_text(json.dumps({"finish_reason": "length"}))
    monkeypatch.setattr(blender, "export", lambda *a, **kw: {"exec": 0, "status": "ERR_EXEC"})
    result = scoring.geometry(tmp_path, tmp_path / TARGET, "blender", False, policy)
    assert result["status"] == ("skipped" if expected == "fail" else "ERR_EXEC")
