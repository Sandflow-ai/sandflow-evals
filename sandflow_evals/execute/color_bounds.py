"""Bound finite RGB channels without changing colour spaces or accepting malformed colours."""
from functools import wraps

import numpy as np


def bound_rgb(value):
    if isinstance(value, np.ndarray) and value.dtype.kind in "fiu":
        return np.where(np.isfinite(value), np.clip(value, 0, 1), value)
    if isinstance(value, (tuple, list)) and len(value) == 3 and all(
        isinstance(channel, (int, float)) and not isinstance(channel, bool) for channel in value
    ):
        return type(value)(min(1, max(0, channel)) if isinstance(channel, int) or np.isfinite(channel) else channel
                           for channel in value)
    return value


def bounded_function(function):
    @wraps(function)
    def wrapped(*args):
        return bound_rgb(function(*args))

    return wrapped
