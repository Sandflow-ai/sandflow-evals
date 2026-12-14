import inspect

import numpy as np

from sandflow_evals.execute.color_bounds import bound_rgb, bounded_function


def test_bounds_finite_components_without_changing_color_space():
    assert bound_rgb((-0.2, 0.5, 1.1)) == (0, 0.5, 1)
    assert bound_rgb("#80ff00") == "#80ff00"
    assert bound_rgb((True, 0.5, 2)) == (True, 0.5, 2)
    values = np.array([[-0.3, 0.25, 1.12], [float("nan"), float("inf"), 1.]])
    np.testing.assert_array_equal(bound_rgb(values), [[0, 0.25, 1], [np.nan, np.inf, 1]])
    assert values[0, 2] == 1.12


def test_bounded_color_function_keeps_sand3d_callable_signature():
    def color(x, y, z, normal):
        return (x, y, normal[2])

    bounded = bounded_function(color)
    assert inspect.signature(bounded) == inspect.signature(color)
    assert bounded(1.05, 0.1, 0.3, (0, 0, -1)) == (1, 0.1, 0)
