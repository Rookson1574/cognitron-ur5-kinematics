"""Random pose sampler for Objective 1 baseline tests."""

import numpy as np
import pandas as pd


def random_quaternion(rng: np.random.Generator) -> np.ndarray:
    """Sample a uniform random unit quaternion (qw, qx, qy, qz)."""
    # Shoemake's method: sample from normal distribution and normalise
    u = rng.standard_normal(4)
    u /= np.linalg.norm(u)
    # Ensure consistent sign convention (qw >= 0)
    if u[0] < 0:
        u = -u
    return u  # (qw, qx, qy, qz)


def sample_poses(
    n: int = 100,
    x_range=(0.3, 0.7),
    y_range=(-0.3, 0.3),
    z_range=(0.2, 0.7),
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate n random Cartesian poses in front of the UR5.

    Returns a DataFrame with columns:
        Waypoint_idx, x, y, z, qw, qx, qy, qz
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        x = rng.uniform(*x_range)
        y = rng.uniform(*y_range)
        z = rng.uniform(*z_range)
        qw, qx, qy, qz = random_quaternion(rng)
        rows.append({
            "Waypoint_idx": i,
            "x": round(float(x), 6),
            "y": round(float(y), 6),
            "z": round(float(z), 6),
            "qw": round(float(qw), 8),
            "qx": round(float(qx), 8),
            "qy": round(float(qy), 8),
            "qz": round(float(qz), 8),
        })
    return pd.DataFrame(rows)
