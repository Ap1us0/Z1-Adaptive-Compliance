"""Actor-only inference helpers. Inputs are SI units in the robot base frame."""

import numpy as np

LOW = np.array([42.0, 300.0, 42.0, 350.0])
HIGH = np.array([135.0, 1550.0, 145.0, 1700.0])
RATE = np.array([4.0, 45.0, 4.0, 45.0])
INITIAL = np.array([85.0, 900.0, 90.0, 1050.0])


def encode(
    q, qd, xyz, velocity, nominal, nominal_velocity, force, gains, u, history=None
):
    """Return actor observation and current frame to retain until next 20 ms sample."""
    x = np.concatenate(
        (
            q / 3,
            qd / 2,
            (xyz - nominal) / 0.05,
            (velocity - nominal_velocity) / 0.3,
            force / 20,
            gains / INITIAL - 1,
            u,
        )
    ).astype(np.float32)
    if x.shape != (27,) or not np.all(np.isfinite(x)):
        raise ValueError("Invalid measured observation")
    return np.concatenate((x, history if history is not None else x)), x


def update_gains(gains, action):
    """Integrate normalized [dBu,dKu,dBv,dKv] once per policy tick."""
    if action.shape != (4,) or not np.isfinite(action).all():
        raise ValueError("Expected four finite increments")
    return np.clip(gains + np.clip(action, -1.0, 1.0) * RATE, LOW, HIGH)
