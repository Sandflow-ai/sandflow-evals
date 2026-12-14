"""Load the pinned validation population and verify its packaged checksum."""
from hashlib import sha256
import json
from pathlib import Path

SAMPLE = Path(__file__).resolve().parents[2] / "data/sand3d-bench.json"
PROVENANCE = ("id", "usda_path", "usda_sha256", "label", "repo", "revision")


def read_sample():
    data = SAMPLE.read_bytes()
    if sha256(data).hexdigest() != SAMPLE.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Sand3D-Bench sample SHA-256 mismatch")
    return json.loads(data)["items"]
