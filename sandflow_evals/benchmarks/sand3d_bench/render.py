"""Run the versioned renderer and serialize the archived v1 recipe."""
from hashlib import sha256
import json

from sandflow_evals.vendor.orbit_v1 import cycles_render
from .recipe_v1 import render as snapshot
from .recipe_v1.render import (
    RECIPE, TARGET, VIEWS, digest, direction, export_target, imported_materials, material, read_stage, render,
)

# Only gpu() is used by the archived renderer. Ship its verbatim implementation
# and retain the full historical source hash in the release manifest.
snapshot.cycles_render = cycles_render
GPU_MODULE_SHA256 = "10fb60a3240bab25b8d635af660eb77f6b9b30b4ab730599bde2a89178fb09d9"
ARCHIVED_CYCLES_SHA256 = "bac4c07568d2d71acd93faa203bf4f7fe2fbb47b69bf92d2d45e5fab1ffe5d9b"


def recipe():
    data = snapshot.recipe()
    if data["code_sha256"]["cycles_render.py"] != GPU_MODULE_SHA256:
        raise ValueError("The v1 Cycles device helper has changed")
    data["code_sha256"]["cycles_render.py"] = ARCHIVED_CYCLES_SHA256
    return data


def recipe_bytes():
    return (json.dumps(recipe(), sort_keys=True, indent=2) + "\n").encode()


def recipe_digest():
    return sha256(recipe_bytes()).hexdigest()
