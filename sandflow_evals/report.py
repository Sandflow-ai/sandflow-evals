"""Item-level observations and aggregates for the published tables."""
import json

import pandas as pd

CAD = ("vsr_30", "iou_30", "f1_rigid")
CODE = ("exec", "f1_yaw4", "official_chamfer")
CODE_TEXT = ("official_siglip2_text", "official_uni3d_cross")
MEDIANS = {"iou_30", "f1_rigid"}


def observations(frame, benchmark, corrected=True, *, modality=None):
    """Index by item before comparing runs so input ordering cannot affect pairing."""
    frame = frame.set_index("item").sort_index()
    if not frame.index.is_unique:
        raise ValueError("Duplicate item receipts")
    if benchmark == "cadbench":
        def column(field):
            name = "corrected_" + field
            return frame[name] if corrected and name in frame else frame[field]

        values = pd.DataFrame({field: column(field) for field in CAD})
        values["iou_30"] = values.iou_30.where(values.vsr_30.eq(1), 0.)
        values["f1_rigid"] = values.f1_rigid.where(column("exec").eq(1), 0.)
    elif benchmark == "sand3d-bench":
        fields = ["exec", "f1_cube24", "dinov3"]
        if "siglip2" in frame:
            fields.append("siglip2")
        values = frame[fields].astype(float).copy()
        values.loc[values.exec.eq(0), fields[1:]] = 0.
    elif benchmark == "3dcodebench":
        text_only = modality == "text" and set(CODE_TEXT) <= set(frame) and not set(CODE[1:]).intersection(frame)
        values = frame[["exec"] if text_only else list(CODE)].copy()
        if not text_only:
            values["f1_yaw4"] = values.f1_yaw4.where(values.exec.eq(1), 0.)
            values["official_chamfer"] = values.official_chamfer.where(values.exec.eq(1))
        for key in CODE_TEXT:
            if key in frame:
                values[key] = frame[key].fillna(0.).where(values.exec.eq(1), 0.)
    else:
        raise ValueError(benchmark)
    for field in values:
        if field != "official_chamfer" and values[field].isna().any():
            raise ValueError(f"Incomplete scores for {field}")
    return values


def aggregate(values):
    return {field: series.median() if field in MEDIANS else series.mean()
            for field, series in values.items()}


def load(directory, *, corrected=True):
    metadata = json.loads((directory / "run.json").read_text())
    frame = pd.read_parquet(directory / "scores.parquet")
    return metadata, observations(frame, metadata["benchmark"], corrected, modality=metadata.get("modality"))


def table_cells(values, marks=None, official=None):
    """Render README precision, direction marks and differing official CAD values."""
    marks = marks or {}
    raw = aggregate(official) if official is not None else {}
    cells = {}
    for field, value in aggregate(values).items():
        text = f"{value * 100:.1f} %" if field == "exec" else f"{value:.3f}"
        suffix = ""
        if field in ("iou_30", "vsr_30") and field in raw and f"{raw[field]:.3f}" != text:
            suffix = f" ({raw[field]:.3f})"
        if marks.get(field):
            text += " " + marks[field]
        cells[field] = text + suffix
    return cells


def report(directory, by=None):
    meta, values = load(directory)
    official = load(directory, corrected=False)[1] if meta["benchmark"] == "cadbench" else None
    print(pd.Series(table_cells(values, official=official)).to_string())
    if by:
        if meta["benchmark"] == "3dcodebench":
            from .benchmarks.code3d.dataset import categories
            labels = values.index.str.removesuffix("_seed0").map(categories(212))
        elif meta["benchmark"] == "sand3d-bench":
            from .benchmarks.sand3d_bench.sample import read_sample
            labels = values.index.map({r["id"]: r["label"] for r in read_sample()})
        else:
            labels = values.index.str.split("/").str[0]
        for label, group in values.groupby(labels):
            raw = official.loc[group.index] if official is not None else None
            print(label, pd.Series(table_cells(group, official=raw)).to_string(), sep="\n")
