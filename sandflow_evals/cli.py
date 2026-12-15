"""Run or rescore Sandflow benchmarks and aggregate their receipts."""
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import argparse
from itertools import batched
import json
from pathlib import Path

from .models.sources import API_SOURCES, model_source

MODES = {"3dcodebench": ("text", "official", "orbit"), "cadbench": ("singleview", "multiview"),
         "sand3d-bench": ("orbit",)}
SCORED_BENCHMARKS = frozenset(MODES)
EXTRA_CASES = {}


def register_mode(benchmark, modality, loader):
    if modality not in MODES.get(benchmark, ()):
        MODES[benchmark] = (*MODES.get(benchmark, ()), modality)
    EXTRA_CASES[benchmark, modality] = loader


def cases(benchmark, modality, cache, selected, limit, *, families=None, with_images=True, hub=False):
    if (benchmark, modality) in EXTRA_CASES:
        yield from EXTRA_CASES[benchmark, modality](cache, selected, limit)
    elif benchmark == "sand3d-bench":
        from .benchmarks.sand3d_bench.mode import cases as orbit_cases
        yield from orbit_cases(cache, selected, limit, hub=hub)
    elif benchmark == "3dcodebench":
        from .benchmarks.code3d import dataset

        names = selected or sorted(dataset.categories(212).keys() - dataset.NO_TARGET)
        yield from dataset.cases(modality, cache, names[:limit])
    elif benchmark == "cadbench":
        from .benchmarks.cadbench.inputs import prepare
        from .benchmarks.cadbench.sample import SCORED_FAMILIES, items

        included = families or SCORED_FAMILIES
        families = {}
        keys = [(family, item, label) for family, ids in items().items() if family in included for item, label in ids.items()
                if not selected or f"{family}/{item}" in selected]
        for family, item, label in keys[:limit]:
            families.setdefault(family, {})[item] = label
        required = ["target.stl"]
        if with_images:
            required += ["singleview.png", "multiview.png", *(f"view{i}.png" for i in range(1, 5))]
        missing = {family: {item: label for item, label in ids.items()
                            if not all((cache / family / item / name).is_file() for name in required)}
                   for family, ids in families.items()}
        missing = {family: ids for family, ids in missing.items() if ids}
        if missing:
            prepare(cache, families=missing, with_images=with_images)
        for family, ids in families.items():
            for item in ids:
                directory = cache / family / item
                names = ["singleview.png"] if modality == "singleview" else [f"view{i}.png" for i in range(1, 5)]
                yield f"{family}/{item}", "", [directory / name for name in names], directory / "target.stl"


def score_item(benchmark, path, target, execution, *, replay=False, item_chamfer=True, truncation="execute"):
    if benchmark == "sand3d-bench":
        from .benchmarks.sand3d_bench.scoring import geometry
        return geometry(path, target, execution, replay, truncation)
    mesh = path / "mesh.glb"
    program = path / "program.py"
    if benchmark == "3dcodebench":
        from .benchmarks.code3d.score import score
        from .execute.blender import export

        receipt = path / "execution.json"
        result = json.loads(receipt.read_text()) if replay or receipt.exists() else export(program, mesh, kind=execution)
        return {**result, **score(mesh, target, item_chamfer=item_chamfer)}
    from .benchmarks.cadbench.score import run_item

    if replay and not (path / "execution.json").exists():
        raise FileNotFoundError(path / "execution.json")
    return run_item(program.read_text(), path, target, execution=None if replay else execution)


def run(args):
    scored = args.benchmark in SCORED_BENCHMARKS
    if args.action == "score" and not scored:
        raise ValueError(f"Scoring is unavailable for {args.benchmark}")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_file = out / "run.json"
    if args.action in ("run", "rescore"):
        extra = {}
        source = args.model
        if args.action == "rescore":
            if not scored or args.modality == "orbit":
                raise ValueError("This track has no published outputs")
            from .rescore import Published
            model = Published(args.benchmark, args.modality, args.model, args.checkout, args.families)
            source = "published:" + args.model
        else:
            extra = ({"revision": args.revision, "snapshot": args.snapshot}
                     if args.model.startswith(("hf:", "vllm-chat:")) else {})
            model = model_source(args.model, benchmark=args.benchmark, modality=args.modality, **extra)
        kind = model.execution
        metadata = {"source": source, "revision": model.revision, "benchmark": args.benchmark,
                    "modality": args.modality, "execution": kind}
        if args.action == "rescore":
            metadata["variable"] = model.variable
        if source.startswith(("hf:", "vllm-chat:")):
            metadata["vllm_version"] = version("vllm")
        if args.system:
            metadata["system"] = args.system
        if extra.get("snapshot"):
            metadata["snapshot"] = str(extra["snapshot"])
        previous = json.loads(run_file.read_text()) if run_file.exists() else None
        if args.benchmark == "sand3d-bench":
            from .benchmarks.sand3d_bench.scoring import truncation_policy

            # Earlier releases executed truncated code on every source.
            policy = truncation_policy(source) if previous is None else previous.setdefault("truncation", "execute")
            metadata["truncation"] = args.truncation or policy
        if previous is not None and previous != metadata:
            raise ValueError("Choose a new output directory for a different run")
        run_file.write_text(json.dumps(metadata, indent=2) + "\n")
    else:
        metadata = json.loads(run_file.read_text())
        kind = metadata["execution"]
        if (args.benchmark, args.modality) != (metadata["benchmark"], metadata["modality"]):
            raise ValueError("Benchmark and modality differ from the run being rescored")
    cache = args.cache if args.cache else out / "inputs"
    prefix = metadata["source"].split(":", 1)[0]
    api_source = prefix in API_SOURCES
    item_sampling = api_source or prefix == "vllm-chat"
    chamfer = args.chamfer or ("item" if item_sampling else "group")
    if args.historical_cohorts and (args.benchmark != "3dcodebench" or chamfer != "group"):
        raise ValueError("--historical-cohorts requires group Chamfer on 3DCodeBench")
    rows = []
    targets = {}
    cad_jobs = []
    # Without --cache, Sand3D-Bench reads the released inputs from the Hub into the output directory.
    population = cases(args.benchmark, args.modality, cache, args.items, args.limit,
                       families=args.families, with_images=args.action == "run", hub=args.cache is None)
    for batch in batched(population, 16):
        if args.verify_targets:
            from .benchmarks.code3d.dataset import verify_target
            for item, _, _, target in batch:
                verify_target(item, target)
        pending = []
        for case in batch:
            item, _, _, _ = case
            directory = out / "items" / item / args.modality
            if args.action in ("run", "rescore") and not (directory / "program.py").exists():
                pending.append(case)
        if pending:
            from .benchmarks.cadbench.prompt import extract_code
            from .vendor.code3d.core.inputs import strip_code_fence

            for case, (response, prompt, receipt) in zip(pending, model.generate(pending), strict=True):
                path = out / "items" / case[0] / args.modality
                path.mkdir(parents=True, exist_ok=True)
                (path / "prompt.txt").write_text(prompt)
                (path / "response.txt").write_text(response)
                (path / "generation.json").write_text(json.dumps(receipt, default=str))
                if metadata["source"].startswith("vllm-chat:") and "</think>" in response:
                    reasoning, response = response.split("</think>", 1)
                    (path / "reasoning.txt").write_text(reasoning)
                cad_api = args.benchmark == "cadbench" and api_source
                extract = extract_code if cad_api else strip_code_fence
                program = response if kind == "sand3d" or args.action == "rescore" else extract(response)
                (path / "program.py").write_text("" if receipt.get("refused") else program)
        if not scored:
            continue
        if args.benchmark == "3dcodebench" and kind == "sand3d" and args.action == "run":
            from .execute.blender import export

            def export_item(case):
                path = out / "items" / case[0] / args.modality
                if not (path / "execution.json").exists():
                    export(path / "program.py", path / "mesh.glb", kind=kind)
            with ThreadPoolExecutor(args.exec_workers) as pool:
                list(pool.map(export_item, batch))
        for item, _, _, target in batch:
            path = out / "items" / item / args.modality
            if args.benchmark == "cadbench":
                if args.action == "score" and not (path / "execution.json").exists():
                    raise FileNotFoundError(path / "execution.json")
                cad_jobs.append(((path / "program.py").read_text(), path, target, metadata.get("variable", "result"), kind))
                targets[item] = target
                continue
            row = score_item(args.benchmark, path, target, kind, replay=args.action == "score",
                             item_chamfer=chamfer == "item", truncation=metadata.get("truncation", "execute"))
            row.update(item=item, modality=args.modality, model=metadata["source"])
            rows.append(row)
            targets[item] = target
            (path / "score.json").write_text(json.dumps(row))
            print(item, row["status"], flush=True)
    if cad_jobs:
        from .benchmarks.cadbench.score import score_many

        import os
        import platform

        (out / "scoring.json").write_text(json.dumps(dict(
            architecture=platform.machine(), cpu=platform.processor(), cores=os.cpu_count(),
            workers=args.workers, exec_workers=args.exec_workers, execution=args.execution)))
        rows = score_many(cad_jobs, args.workers, exec_workers=args.exec_workers, corrected=args.execution == "corrected")
        for item, row, job in zip(targets, rows, cad_jobs, strict=True):
            row.update(item=item, modality=args.modality, model=metadata["source"])
            (job[1] / "score.json").write_text(json.dumps(row))
    if args.benchmark == "3dcodebench" and chamfer == "group":
        from .benchmarks.code3d.score import group_chamfer

        group_chamfer(out, args.modality, rows, targets, historical_cohorts=args.historical_cohorts)
    if args.encoders and args.benchmark == "3dcodebench":
        from .benchmarks.code3d.encoders import score

        score(out, args.modality, targets, rows, neutral_meshes=True,
              metrics_filter={"shape_uni3d", "text_image_similarity"} if args.modality == "text" else None)
    if args.benchmark == "sand3d-bench":
        from .benchmarks.sand3d_bench.scoring import clay
        clay(out, cache, targets, rows, workers=args.render_workers)
    if args.benchmark in ("3dcodebench", "sand3d-bench"):
        for row in rows:
            (out / "items" / row["item"] / args.modality / "score.json").write_text(json.dumps(row))
    if scored:
        write_scores(out, rows)


def write_scores(out, rows):
    import pandas as pd

    pd.DataFrame(rows).to_parquet(out / "scores.parquet", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "score", "rescore"):
        sub = actions.add_parser(name)
        sub.add_argument("benchmark", choices=MODES)
        sub.add_argument("modality", choices=sorted(set(sum(MODES.values(), ()))))
        sub.add_argument("--output", required=True, type=Path)
        sub.add_argument("--cache", type=Path)
        sub.add_argument("--items", nargs="+")
        sub.add_argument("--execution", choices=("official", "corrected"), default="corrected")
        sub.add_argument("--exec-workers", type=int, default=2, help="parallel Sand3D exports")
        sub.add_argument("--workers", type=int, default=1)
        sub.add_argument("--families", nargs="+", choices=("benchA", "benchB", "benchE", "benchF", "benchM", "benchO"))
        sub.add_argument("--limit", type=int)
        sub.add_argument("--chamfer", choices=("group", "item"))
        sub.add_argument("--historical-cohorts", action="store_true", help="restart group Chamfer sampling for each release cohort")
        sub.add_argument("--verify-targets", action="store_true")
        sub.add_argument("--encoders", action="store_true", help="run the official 3DCodeBench encoder metrics")
        sub.add_argument("--render-workers", type=int, default=2, help="parallel Sand3D-Bench clay renders")
        if name == "run":
            sub.add_argument("--truncation", choices=("execute", "fail"), help="Sand3D-Bench token-limit policy")
        if name == "rescore":
            sub.add_argument("--checkout", type=Path)
        if name in ("run", "rescore"):
            sub.add_argument("--model", required=True)
            sub.add_argument("--system", help="published display name for bootstrap seeding")
            sub.add_argument("--revision")
            sub.add_argument("--snapshot", type=Path)
    summary = actions.add_parser("report")
    summary.add_argument("--by", choices=("label",))
    summary.add_argument("output", type=Path)
    comparison = actions.add_parser("compare")
    comparison.add_argument("runs", type=Path, nargs="+")
    comparison.add_argument("--reference", type=Path, required=True)
    published = actions.add_parser("results", help="recompute a published table from the results dataset")
    published.add_argument("benchmark", choices=("3dcodebench", "cadbench", "sand3d-bench"))
    published.add_argument("--revision", help="dataset tag on the Hub (default: the one the README cites)")
    published.add_argument("--data", type=Path, help="local copy of the dataset instead of the Hub")
    args = parser.parse_args()
    if args.action == "results":
        from .results import REVISION, show
        show(args.benchmark, args.revision or REVISION, args.data)
    elif args.action == "compare":
        from .stats import compare
        compare(args.runs, args.reference)
    elif args.action == "report":
        from .report import report
        report(args.output, args.by)
    elif getattr(args, "truncation", None) and args.benchmark != "sand3d-bench":
        parser.error("--truncation applies to Sand3D-Bench")
    elif args.render_workers < 1:
        parser.error("--render-workers must be positive")
    elif args.modality not in MODES[args.benchmark]:
        parser.error(f"{args.modality} is not a modality of {args.benchmark}")
    elif args.verify_targets and (args.benchmark != "3dcodebench" or args.modality == "orbit"):
        parser.error("--verify-targets applies to text and official 3DCodeBench references")
    else:
        run(args)


if __name__ == "__main__":
    main()
