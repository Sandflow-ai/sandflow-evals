"""Build orbit inputs from the pinned Hugging Face USDA assets."""
import errno
import json
import os
from pathlib import Path
import posixpath
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from .render import TARGET, VIEWS, digest, recipe_digest


def download(row, cache):
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(row["repo"], row["usda_path"], repo_type="dataset",
                                revision=row["revision"], cache_dir=cache))
    if digest(path) != row["usda_sha256"]:
        raise ValueError(f"Wrong USDA SHA-256: {row['id']}")
    with path.open("rb") as stream:
        for line in stream:
            match = re.search(rb"\basset inputs:file\s*=\s*@([^@]+)@", line)
            if match:
                texture = match[1].decode()
                relative = posixpath.normpath(posixpath.join(posixpath.dirname(row["usda_path"]), texture))
                if ":" in texture or relative.startswith(("/", "../")):
                    raise ValueError(f"USD texture is outside the pinned repository: {texture}")
                hf_hub_download(row["repo"], relative, repo_type="dataset",
                                revision=row["revision"], cache_dir=cache)
    return path


def blender_module(module, *args):
    # Make the installed harness visible to the separate Blender interpreter.
    # Use the package path alone, never the harness interpreter's site-packages.
    command = [os.environ.get("BLENDER_PYTHON", sys.executable),
               str(Path(__file__).with_name("blender_worker.py")), module, *map(str, args)]
    subprocess.run(command, check=True, timeout=1200)


def prepare(row, cache, device):
    directory = cache / "items" / row["id"]
    receipt = directory / "receipt.json"
    if not receipt.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        usd = download(row, cache / "hf")
        with TemporaryDirectory(dir=directory.parent) as temporary:
            stage = Path(temporary) / "item"
            stage.mkdir()
            blender_module("worker", usd, stage, device)
            stats = json.loads((stage / "receipt.json").read_text())
            hashes = {name: digest(stage / name) for name in (*VIEWS, TARGET)}
            parity = {name: value == row["files_sha256"][name] for name, value in hashes.items()}
            (stage / "receipt.json").write_text(json.dumps(row | stats | {
                "matches_archived_sha256": parity,
                "recipe_sha256": recipe_digest(), "files_sha256": hashes}))
            try:
                stage.rename(directory)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
    record = json.loads(receipt.read_text())
    if (record["usda_sha256"] != row["usda_sha256"] or record["recipe_sha256"] != recipe_digest()
            or record["render_device"] != device):
        raise ValueError(f"Incompatible cached orbit for {row['id']}")
    for name in (*VIEWS, TARGET):
        if digest(directory / name) != record["files_sha256"][name]:
            raise ValueError(f"Damaged cached input: {directory / name}")
    return directory


def main():
    import argparse
    from .mode import cases

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--items", nargs="+")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    for item, _, _, target in cases(args.cache, args.items, args.limit):
        print(item, target, flush=True)


if __name__ == "__main__":
    main()
