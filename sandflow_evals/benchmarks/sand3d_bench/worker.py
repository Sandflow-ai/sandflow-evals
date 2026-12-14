"""Run the material input recipe in the Blender Python environment."""
import inspect
import json
from pathlib import Path
import sys

from . import render as frozen


def main():
    usd, output, device = sys.argv[1:]
    render = frozen.render
    if device == "cpu":
        source = inspect.getsource(render)
        selector = 'device = cycles_render.gpu(bpy)\n    scene.cycles.device = "GPU"'
        if source.count(selector) != 1:
            raise ValueError("Unexpected frozen Cycles device selector")
        source = source.replace(selector, 'device = {"backend": "CPU"}\n    scene.cycles.device = "CPU"')
        scope = render.__globals__.copy()
        exec(compile(source, __file__, "exec"), scope)
        render = scope["render"]
    stats = render(Path(usd), Path(output))
    (Path(output) / "receipt.json").write_text(json.dumps(stats | {"render_device": device}))


if __name__ == "__main__":
    main()
