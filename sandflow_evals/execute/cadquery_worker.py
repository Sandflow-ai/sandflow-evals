"""Execute one CadQuery response with the official mesh exporter in the sandbox."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from sandflow_evals.vendor.cadbench.Eval.execution import get_mesh_safe


if __name__ == "__main__":
    get_mesh = get_mesh_safe
    if sys.argv[2:] == ["--single-namespace"]:
        from sandflow_evals.execute.cadbench_single_namespace import get_mesh

    start = time.monotonic()
    try:
        mesh = get_mesh(Path("program.py").read_text(), sys.argv[1])
        if mesh is None or mesh.is_empty:
            raise ValueError("Empty mesh")
        np.savez("raw.npz", vertices=mesh.vertices, faces=mesh.faces)
        mesh.vertices = mesh.vertices[:, [0, 2, 1]] * [1, 1, -1]
        mesh.export("mesh.glb")
        result = {"error": None}
    except Exception as error:
        result = {"error": str(error)}
    result["latency_source"] = "worker"
    result["latency_s"] = time.monotonic() - start
    Path("execution.json").write_text(json.dumps(result))
