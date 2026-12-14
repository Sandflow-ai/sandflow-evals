"""Expose the harness package to a Blender interpreter with its own dependencies."""
from pathlib import Path
import runpy
import sys
from types import ModuleType


def main():
    package = ModuleType("sandflow_evals")
    package.__path__ = [str(Path(__file__).resolve().parents[2])]
    sys.modules[package.__name__] = package
    module = sys.argv.pop(1)
    if module not in ("worker", "clay_render"):
        raise ValueError(module)
    runpy.run_module("sandflow_evals.benchmarks.sand3d_bench." + module, run_name="__main__")


if __name__ == "__main__":
    main()
