"""Published result tables, recomputed from the item-level results dataset on Hugging Face.

Each benchmark config of the dataset holds one row per task and per system: the program, its execution and
its metrics. The README tables are aggregates of these rows, computed with the same rules as `report`.
"""
from pathlib import Path

import pandas as pd

from .report import observations, table_cells

REPO = "Sandflow/sandflow-evals-results"
REVISION = "v1"
CONFIGS = {"3dcodebench": "3dcodebench-official", "cadbench": "cadbench-singleview", "sand3d-bench": "sand3d-bench-orbit"}
COLUMNS = {
    "3dcodebench": (("exec", "f1_yaw4", "official_chamfer"),
                    {"executed": "exec", "f1_rigid": "f1_yaw4", "chamfer_official": "official_chamfer"}),
    # Corrected execution is the default; the official evaluator's values keep the unprefixed names.
    "cadbench": (("vsr_30", "iou_30", "f1_rigid"),
                 {"executed": "corrected_exec", "executed_original": "exec", "vsr_30": "corrected_vsr_30",
                  "vsr_30_original": "vsr_30", "iou_30": "corrected_iou_30", "iou_30_original": "iou_30",
                  "f1_rigid": "corrected_f1_rigid"}),
    "sand3d-bench": (("exec", "f1_cube24", "dinov3"),
                     {"executed": "exec", "f1_rigid": "f1_cube24", "dinov3_clay": "dinov3"}),
}


def load(benchmark, revision=REVISION, data=None):
    """Rows of one benchmark, from a local copy of the dataset (`data`) or from the Hub at `revision`."""
    path = f"{CONFIGS[benchmark]}/test.parquet"
    if data is None:
        from huggingface_hub import hf_hub_download

        return pd.read_parquet(hf_hub_download(REPO, path, repo_type="dataset", revision=revision))
    return pd.read_parquet(Path(data) / path)


def cells(frame, benchmark):
    """README cells of every system in `frame`, in table column order, keyed by display name."""
    fields, rename = COLUMNS[benchmark]
    frame = frame.rename(columns={"item_id": "item", **rename})
    if benchmark == "cadbench":
        # F-Score@2% has no official-evaluator value: both views read the corrected one.
        frame["f1_rigid"] = frame["corrected_f1_rigid"]
    out = {}
    for system, rows in frame.groupby("system", sort=False):
        rows = rows.drop(columns=["system"])
        official = None
        if benchmark == "cadbench" and rows["vsr_30"].notna().all():
            official = observations(rows, benchmark, corrected=False)[["vsr_30", "iou_30"]]
        values = observations(rows, benchmark)
        rendered = table_cells(values[list(fields)], official=official)
        out[system] = [rendered[field] for field in fields]
    return out


def table(benchmark, revision=REVISION, data=None):
    return cells(load(benchmark, revision, data), benchmark)


def show(benchmark, revision=REVISION, data=None):
    frame = pd.DataFrame.from_dict(table(benchmark, revision, data), orient="index",
                                   columns=list(COLUMNS[benchmark][0]))
    print(frame.to_string())
