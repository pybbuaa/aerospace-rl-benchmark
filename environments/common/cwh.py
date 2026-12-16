"""Circular-orbit relative translation with piecewise-constant acceleration."""
from functools import lru_cache

import numpy as np
from scipy.linalg import expm


@lru_cache(maxsize=16)
def cwh_discrete(n: float, dt: float):
    """Exact zero-order hold. State is [radial, along-track, normal, vx, vy, vz]."""
    # Augment the six-state generator with three constant acceleration inputs.
    generator = np.zeros((9, 9))
    generator[:3, 3:6] = generator[3:6, 6:] = np.eye(3)
    generator[3, 0] = 3 * n**2
    generator[3, 4] = 2 * n
    generator[4, 3] = -2 * n
    generator[5, 2] = -n**2
    step = expm(dt * generator)
    step.setflags(write=False)
    return step[:6, :6], step[:6, 6:]
