import pandas as pd
import pytest

from sandflow_evals.benchmarks.cadbench import prompt
from sandflow_evals.benchmarks.cadbench.corrected import classify
from sandflow_evals.models.sources import model_source
from sandflow_evals.models.vllm_chat import benchmark_prompt
from sandflow_evals.report import aggregate, observations
from sandflow_evals.stats import paired


def test_reports_count_failed_items():
    data = pd.DataFrame(dict(item=list("abc"), exec=[0, 1, 1], f1_yaw4=[1, .5, 1],
                             official_chamfer=[1, .25, .75]))
    values = observations(data, "3dcodebench")
    assert aggregate(values) == {"exec": 2/3, "f1_yaw4": .5, "official_chamfer": .5}
    data = data.assign(vsr_30=[0, 0, 1], iou_30=[1, 1, .75], f1_rigid=[1, .5, 1])
    assert aggregate(observations(data, "cadbench")) == {"vsr_30": 1/3, "iou_30": 0, "f1_rigid": .5}


def test_bootstrap_uses_paired_items_and_chamfer_direction():
    values = pd.DataFrame({"official_chamfer": [.2, .3] * 5 + [None]})
    result = paired(values, values + .1, "Example", "official_chamfer")
    assert result["n"] == 10 and result["mark"] == "▲"
    assert result["delta"] == pytest.approx(-.1)
    assert paired(values[:9], values[:9] + .1, "Example", "official_chamfer")["mark"] == ""


def test_scope_classification():
    failure = dict(exec=0, status=0, details="name 'cq' is not defined")
    code = 'import cadquery as cq\ndef part(): return cq.Workplane()\nresult = part()'
    assert classify(failure, code, "result") == "scope"
    assert classify(failure, 'result = cq.Workplane()', "result") == "other_name"


@pytest.mark.parametrize("vendor,accepted", [("Alibaba", True), ("another provider", False), (None, False)])
def test_openrouter_route_and_authors_prompt(monkeypatch, tmp_path, vendor, accepted):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    source = model_source("openrouter:qwen/qwen4-35b-a3b", benchmark="cadbench", modality="multiview")
    paths = [tmp_path / "view1.png"]
    expected = (prompt.SYSTEM, prompt.USER, [tmp_path / "multiview.png"])
    assert benchmark_prompt("cadbench", "multiview", "", paths) == expected

    def chat(*args, **kwargs):
        assert args == expected
        assert kwargs == dict(images_first=True, system_as_parts=True)
        return "Comment\n```python\nresult = 1\n```", dict(http_status=200, error=None, provider=vendor)

    monkeypatch.setattr(source, "chat", chat)
    response, _, receipt = next(source.generate([("part", "", paths, None)]))
    assert prompt.extract_code(response) == "result = 1"
    assert bool(receipt.get("refused")) != accepted


def test_cad_clock_requires_worker_timestamp():
    from sandflow_evals.benchmarks.cadbench.score import finish

    def timed(source, elapsed):
        return finish(dict(exec=1, status=1, official_s=3, **{"Aligned IoU": .8}),
                      dict(exec=1, latency_source=source, latency_s=elapsed), None, None, False)

    assert timed("worker", 27)["iou_30"] == .8
    assert timed("worker", 28)["vsr_30"] == 0
    with pytest.raises(ValueError, match="Missing or unaudited worker clock"):
        timed("parent", 1)


def test_group_chamfer_handles_failed_exports(tmp_path):
    import trimesh
    from sandflow_evals.benchmarks.code3d.score import group_chamfer

    part = "Book_seed0"
    missing = "Leaf_seed0"
    mesh = tmp_path / "items" / part / "official" / "mesh.glb"
    mesh.parent.mkdir(parents=True)
    trimesh.creation.box().export(mesh)
    rows = [{"item": part}, {"item": missing}]
    group_chamfer(tmp_path, "official", rows, {part: mesh, missing: mesh})
    assert rows[0]["official_chamfer"] >= 0
    assert rows[1]["official_chamfer"] is None


def test_verify_only_copied_targets(tmp_path, monkeypatch, capsys):
    import hashlib
    from sandflow_evals.benchmarks.code3d import dataset

    target = tmp_path / "target.glb"
    target.write_bytes(b"frozen")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    monkeypatch.setattr(dataset, "SUBSET", tmp_path / "categories.json")
    (tmp_path / "bench-3dcodebench-targets.sha256").write_text(f"{digest}  Copy_seed0/target.glb\n")
    assert dataset.verify_target("Copy_seed0", target)
    target.write_bytes(b"different")
    with pytest.raises(ValueError, match="digest mismatch"):
        dataset.verify_target("Copy_seed0", target)
    assert not dataset.verify_target("Export_seed0", target)
    assert "unverified" in capsys.readouterr().out


def test_rescore_plans_only_selected_published_jobs(tmp_path, monkeypatch):
    from sandflow_evals.benchmarks.code3d import dataset
    from sandflow_evals.benchmarks.cadbench import score, sample
    from sandflow_evals.rescore import Published
    import subprocess

    rows = [dict(model=model, instance=item, factory="Leaf", code=model + item)
            for model in ("one", "two") for item in ("Leaf_seed0", "Leaf_seed1")]
    monkeypatch.setattr(dataset, "published", lambda modality: rows)
    model = Published("3dcodebench", "official", "one", None, None)
    assert model.programs == {"Leaf_seed0": "oneLeaf_seed0"}

    def published(checkout, draw, *, model_name, modality, families):
        assert (checkout, draw, model_name, modality, families) == (
            tmp_path, "final", "cadrille_ourimages", "singleview", ["benchO"])
        yield dict(family="benchO", file_id="123", program="r = part()", variable="r")

    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: sample.CODE_REV)
    monkeypatch.setattr(score, "published", published)
    model = Published("cadbench", "singleview", "cadrille_ourimages", tmp_path, ["benchO"])
    assert model.programs == {"benchO/123": "r = part()"}
    assert model.variable == "r"


def test_compare_prints_paired_cell(tmp_path, capsys):
    import json
    from sandflow_evals.stats import compare

    candidate, reference = (tmp_path / name for name in ("one", "two"))
    for directory, value in ((candidate, 1.), (reference, 0.)):
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps(dict(
            source="api:" + directory.name, benchmark="3dcodebench", modality="official")))
        pd.DataFrame(dict(item=range(10), exec=1, f1_yaw4=value, official_chamfer=.3)).to_parquet(
            directory / "scores.parquet")
    compare([candidate], reference)
    assert "one\tf1_yaw4\t1.000 ▲" in capsys.readouterr().out


def test_compare_text_encoders_without_geometry(tmp_path, capsys):
    import json
    from sandflow_evals.stats import compare

    candidate, reference = (tmp_path / name for name in ("candidate", "reference"))
    frame = pd.DataFrame(dict(item=range(10), exec=[0] + [1] * 9,
                              official_siglip2_text=.2, official_uni3d_cross=.5))
    for directory in (candidate, reference):
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps(dict(
            system=directory.name, benchmark="3dcodebench", modality="text")))
    frame.to_parquet(candidate / "scores.parquet")
    frame.assign(f1_yaw4=.5, official_chamfer=.1, official_uni3d_cross=.1).to_parquet(reference / "scores.parquet")
    compare([candidate], reference)
    assert capsys.readouterr().out.splitlines() == [
        "candidate\texec\t90.0 %",
        "candidate\tofficial_siglip2_text\t0.180",
        "candidate\tofficial_uni3d_cross\t0.450 ▲",
    ]


def test_score_many_replays_only_scope_failures(tmp_path, monkeypatch):
    from concurrent.futures import Future
    import sys
    from types import SimpleNamespace
    from sandflow_evals.benchmarks.cadbench import score

    class Pool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def schedule(self, fn, args, timeout):
            assert timeout == score.HARD
            result = Future()
            result.set_result(fn(*args))
            return result

        def map(self, fn, jobs):
            result = Future()
            result.set_result(map(fn, jobs))
            return result

    calls = []

    def execute(program, directory, variable, execution, single):
        calls.append((program, single))
        return dict(exec=int(single), latency_source="worker", latency_s=1), None

    def evaluate(request):
        program, _, receipt, _ = request
        return dict(receipt, status=receipt["exec"], official_s=1, details="name 'cq' is not defined",
                    **{"Aligned IoU": .5})

    monkeypatch.setitem(sys.modules, "pebble", SimpleNamespace(ProcessPool=Pool, ProcessExpired=RuntimeError))
    monkeypatch.setattr(score, "execute", execute)
    monkeypatch.setattr(score, "evaluate", evaluate)
    monkeypatch.setattr(score, "rigid_files", lambda paths: dict(f1_rigid=.8))
    programs = ["import cadquery as cq\ndef body(): return cq.Workplane()\nresult = body()", "result = cq"]
    jobs = [(program, tmp_path, None, "result", "cadquery") for program in programs]
    fixed, failed = score.score_many(jobs, 1)
    assert fixed["vsr_30"] == 0 and fixed["corrected_iou_30"] == .5 and fixed["corrected_f1_rigid"] == .8
    assert not failed["corrected_exec"]
    assert calls == [(programs[0], False), (programs[1], False), (programs[0], True)]


@pytest.mark.parametrize("source,refused,program", [
    ("openrouter:example", True, ""),
    ("vllm-chat:example", False, "# header\nresult = 1"),
])
def test_run_archives_response_before_program_extraction(source, refused, program, tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    from sandflow_evals import cli
    from sandflow_evals.benchmarks.cadbench import score

    response = "# header\n```python\nresult = 1\n```"
    if source.startswith("vllm-chat:"):
        response = "thinking</think>" + response
    model = SimpleNamespace(execution="cadquery", revision="abc",
                            generate=lambda batch: [(response, "", {"refused": refused})])
    monkeypatch.setattr(cli, "model_source", lambda *a, **kw: model)
    monkeypatch.setattr(cli, "version", lambda package: "0.29.0")
    monkeypatch.setattr(cli, "cases", lambda *a, **kw: [("benchO/abc", "", [], tmp_path / "target")])
    monkeypatch.setattr(score, "score_many", lambda jobs, workers, **kwargs: [{}])
    monkeypatch.setattr(sys, "argv", ["cli", "run", "cadbench", "singleview", "--model", source,
                                     "--output", str(tmp_path)])
    cli.main()
    directory = tmp_path / "items/benchO/abc/singleview"
    assert (directory / "response.txt").read_text() == response
    assert (directory / "program.py").read_text() == program
    if source.startswith("vllm-chat:"):
        assert (directory / "reasoning.txt").read_text() == "thinking"
        assert json.loads((tmp_path / "run.json").read_text())["vllm_version"] == "0.29.0"
