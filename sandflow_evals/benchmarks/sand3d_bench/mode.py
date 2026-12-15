"""Load the Sand3D-Bench orbit from a verified input archive, the released dataset or a source rebuild."""
import json
import os

from .render import TARGET, VIEWS, digest
from .sample import PROVENANCE, read_sample

FROZEN_RECIPE_SHA256 = "2fc62cbc02601dc47c7ef376476b6ae7b4e939fdeef9d8accc46202f8602862a"


class OrbitCase(tuple):
    """Expose the class label while preserving the model adapters' tuple contract."""

    def __new__(cls, item, images, target, label, header):
        case = super().__new__(cls, (item, "", images, target))
        case.label = label
        case.header = header
        return case


def orbit(cache, selected, limit, *, images_only=False, sample=None, additional_recipes=()):
    frozen = {row["id"]: row for row in (read_sample() if sample is None else sample)}
    sample_path = cache / "sample.json"
    if not sample_path.is_file():
        raise FileNotFoundError(f"Set --cache to the Sand3D-Bench input archive: {sample_path}")
    rows = json.loads(sample_path.read_text())["items"]
    entries = {row["id"]: row for row in rows}
    if len(entries) != len(rows) or entries.keys() - frozen.keys():
        raise ValueError("Archive contains duplicate or unknown Sand3D-Bench IDs")
    missing = set(selected or ()) - entries.keys()
    if missing:
        raise ValueError(f"IDs absent from the archive: {', '.join(sorted(missing))}")
    wanted = sorted(set(selected) if selected else entries)[:limit]
    recipe_hash = digest(cache / "recipe.json")
    if recipe_hash not in (FROZEN_RECIPE_SHA256, *additional_recipes):
        raise ValueError("Archive does not use the current USD material recipe")
    for item in wanted:
        row = entries[item]
        expected = frozen[item]
        if any(row[key] != expected[key] for key in PROVENANCE):
            raise ValueError(f"Archive provenance differs from the frozen sample: {item}")
        if row["recipe_sha256"] != recipe_hash:
            raise ValueError(f"Archive recipe digest mismatch: {item}")
        hashes = row["files_sha256"]
        if "files_sha256" in expected and (
            hashes != expected["files_sha256"] or recipe_hash != expected["recipe_sha256"]
        ):
            raise ValueError(f"Archive differs from the frozen fingerprints: {item}")
        directory = cache / "items" / item
        for name in VIEWS if images_only else (*VIEWS, TARGET):
            if digest(directory / name) != hashes[name]:
                raise ValueError(f"Archive SHA-256 mismatch: {item}/{name}")
        yield OrbitCase(item, [directory / name for name in VIEWS], directory / TARGET,
                        row["label"], expected["header"])


def cases(cache, selected, limit, *, hub=False):
    """Released inputs from the Hub when `hub`, else the archive or source rebuild in `cache`."""
    from .build import prepare

    if hub:
        from .hub import materialize

        wanted = materialize(cache, selected, limit)
        if wanted:
            yield from orbit(cache, wanted, None)
        return
    if (cache / "sample.json").exists():
        yield from orbit(cache, selected, limit)
        return
    rows = {row["id"]: row for row in read_sample()}
    wanted = sorted(set(selected) if selected else rows)
    missing = set(wanted) - rows.keys()
    if missing:
        raise ValueError(f"Unknown Sand3D-Bench IDs: {sorted(missing)}")
    device = os.environ.get("SAND3D_BENCH_DEVICE", "gpu")
    if device not in ("cpu", "gpu"):
        raise ValueError("SAND3D_BENCH_DEVICE must be cpu or gpu")
    for item in wanted[:limit]:
        row = rows[item]
        directory = prepare(row, cache, device)
        yield OrbitCase(item, [directory / name for name in VIEWS], directory / TARGET,
                        row["label"], row["header"])
