"""CADBench's frozen export template with module-style Python name resolution."""

from sandflow_evals.vendor.cadbench.Eval.execution._utils import (
    TEST_TEMPLATE,
    suppress_output,
    suppress_output_os,
)


def get_mesh(code: str, variable_name: str = "solid"):
    with suppress_output_os(), suppress_output():
        namespace = {"__builtins__": __builtins__}
        exec(TEST_TEMPLATE.format(code=code, variable_name=variable_name), namespace)
        return namespace.get("mesh")
