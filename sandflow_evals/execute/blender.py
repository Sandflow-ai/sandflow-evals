"""Execute Blender and Sand3D programs outside the scoring process."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from . import sandbox

CORE = sandbox.PACKAGE / "vendor/code3d/core"


def run_blender(script, directory, *args, timeout=240, python=None):
    return sandbox.run(script, directory, args,
                       python=python or os.environ.get("BLENDER_PYTHON", sys.executable), timeout=timeout)


def program_form(program):
    """The header form the program was generated for; outputs without a receipt are parts."""
    generation = program.with_name("generation.json")
    return json.loads(generation.read_text())["header"]["form"] if generation.exists() else "parts"


def export(program, mesh, *, kind="blender", timeout=240, receipt="execution.json", soft=False,
           preserve_materials=False):
    start = time.monotonic()
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        (stage / "program.py").write_bytes(program.read_bytes())
        if kind == "sand3d":
            script = Path(__file__).with_name("sand3d_worker.py")
            args = ("program.py", "mesh.glb", receipt, "soft" if soft else "strict", program_form(program))
            python = os.environ.get("SAND3D_PYTHON", sys.executable)
        else:
            script = CORE / "export_glb.py"
            args = ("--", "--blender-export", "--script", "program.py", "--out-glb", "./mesh.glb", "--log-path", receipt)
            python = None
        if preserve_materials:
            args += ("--preserve-materials",)
        try:
            proc = run_blender(script, stage, *args, timeout=timeout, python=python)
        except subprocess.TimeoutExpired:
            row = {"status": "ERR_TIMEOUT", "error": f"Execution exceeded {timeout} s"}
        else:
            log = sandbox.artifact(stage / receipt)
            row = json.loads(log) if log else {
                "status": "ERR_EXEC", "error": (proc.stderr or proc.stdout)[-2000:]}
            if row.get("status") == "OK":
                data = sandbox.artifact(stage / "mesh.glb")
                if data:
                    mesh.write_bytes(data)
                else:
                    row.update(status="ERR_EXPORT", error="Missing GLB after successful export")
        worker_latency = row.get("latency_s")
        row.update(exec=int(mesh.exists() and row.get("status") == "OK"),
                   latency_source="worker" if worker_latency is not None else "parent",
                   latency_s=worker_latency if worker_latency is not None else time.monotonic() - start)
    (mesh.parent / receipt).write_text(json.dumps(row))
    return row
