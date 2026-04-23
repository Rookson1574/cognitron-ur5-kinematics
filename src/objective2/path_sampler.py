"""Default path generator for Objective 2: circle in the YZ plane."""

import numpy as np
import pandas as pd
import pybullet as p


def circle_path(
    n: int = 300,
    radius: float = 0.15,
    center: tuple = (0.5, 0.0, 0.4),
    start_angle: float = 0.0,
    n_laps: float = 1.0,
) -> pd.DataFrame:
    """
    Generate a closed circular path in the YZ plane (constant x).

    The TCP orientation is fixed: tool pointing slightly inward and down,
    using Euler [π, 0, 0] (tool Z pointing in the -X world direction),
    which keeps the wrist in a consistent configuration around the loop.

    Returns a DataFrame with columns:
        Waypoint_idx, x, y, z, qw, qx, qy, qz
    """
    cx, cy, cz = center
    angles = np.linspace(start_angle, start_angle + 2 * np.pi * n_laps, n, endpoint=False)

    # Fixed orientation: tool pointing down-and-toward-robot
    # Euler [0, -pi/2, 0] → tool Z toward -Y world, TCP facing "down"
    # This orientation is stable across the full YZ circle.
    qx, qy, qz, qw = p.getQuaternionFromEuler([np.pi, 0.0, 0.0])

    rows = []
    for i, theta in enumerate(angles):
        y = cy + radius * np.cos(theta)
        z = cz + radius * np.sin(theta)
        rows.append({
            "Waypoint_idx": i,
            "x": round(float(cx), 6),
            "y": round(float(y), 6),
            "z": round(float(z), 6),
            "qw": round(float(qw), 8),
            "qx": round(float(qx), 8),
            "qy": round(float(qy), 8),
            "qz": round(float(qz), 8),
        })
    return pd.DataFrame(rows)
