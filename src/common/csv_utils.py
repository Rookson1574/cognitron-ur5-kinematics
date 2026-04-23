"""CSV I/O utilities. Handles quaternion convention conversion."""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional


# Assignment CSV columns (Objective 1 output)
OBJ1_COLS = [
    "Waypoint_idx", "x", "y", "z", "qw", "qx", "qy", "qz",
    "Reachable", "Reason",
]

# Objective 2/3 input (same pose format, no extra columns)
POSE_COLS = ["Waypoint_idx", "x", "y", "z", "qw", "qx", "qy", "qz"]

# Objective 3 extra column
OBJ3_COLS = POSE_COLS + ["target_speed_mm_s"]

# Objective 2 output columns
OBJ2_COLS = POSE_COLS + [
    "q1", "q2", "q3", "q4", "q5", "q6",
    "manipulability", "is_singular",
]

# Objective 3 output columns (velocity_profiler — internal)
OBJ3_OUT_COLS = POSE_COLS + [
    "target_speed_mm_s", "time_s",
    "q1", "q2", "q3", "q4", "q5", "q6",
    "dq1", "dq2", "dq3", "dq4", "dq5", "dq6",
    "ddq1", "ddq2", "ddq3", "ddq4", "ddq5", "ddq6",
    "tcp_speed_mm_s", "vel_limit_ok", "accel_limit_ok",
]

# Objective 3 output columns (time_parameterization — primary deliverable)
OBJ3_TP_COLS = POSE_COLS + [
    "target_speed_mm_s", "timestamp_s",
    "q1", "q2", "q3", "q4", "q5", "q6",
    "q1_dot", "q2_dot", "q3_dot", "q4_dot", "q5_dot", "q6_dot",
    "q1_ddot", "q2_ddot", "q3_ddot", "q4_ddot", "q5_ddot", "q6_ddot",
    "tcp_speed_mm_s",
]


# --------------------------------------------------------------------------
# Quaternion helpers
# --------------------------------------------------------------------------

def csv_quat_to_pybullet(row) -> np.ndarray:
    """
    Assignment CSV stores (qw, qx, qy, qz).
    PyBullet expects (qx, qy, qz, qw).
    """
    return np.array([row["qx"], row["qy"], row["qz"], row["qw"]])


def pybullet_quat_to_csv(quat_pb: np.ndarray) -> dict:
    """
    PyBullet (qx, qy, qz, qw) → assignment CSV dict {qw, qx, qy, qz}.
    """
    qx, qy, qz, qw = quat_pb
    return {"qw": qw, "qx": qx, "qy": qy, "qz": qz}


# --------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------

def save_obj1_csv(
    waypoints: List[dict],
    path: str,
):
    """
    Save Objective 1 CSV.
    Each element of waypoints must have keys:
        Waypoint_idx, x, y, z, qw, qx, qy, qz, Reachable, Reason
    """
    df = pd.DataFrame(waypoints, columns=OBJ1_COLS)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} poses → {path}")


def save_pose_csv(waypoints: List[dict], path: str, extra_cols: Optional[List[str]] = None):
    """Save a pose CSV (Objective 2/3 input format)."""
    cols = POSE_COLS + (extra_cols or [])
    df = pd.DataFrame(waypoints, columns=cols)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} waypoints → {path}")


def save_obj2_csv(rows: List[dict], path: str):
    """
    Save Objective 2 joint-trajectory CSV.
    Each dict must have: Waypoint_idx, x, y, z, qw, qx, qy, qz,
                         q1..q6, manipulability, is_singular
    """
    df = pd.DataFrame(rows, columns=OBJ2_COLS)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} waypoints → {path}")


def save_obj3_csv(rows: List[dict], path: str):
    """
    Save Objective 3 velocity-profiled trajectory CSV.
    Each dict must have all OBJ3_OUT_COLS keys.
    """
    df = pd.DataFrame(rows, columns=OBJ3_OUT_COLS)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} waypoints → {path}")


def save_obj3_tp_csv(rows: List[dict], path: str):
    """Save Objective 3 time-parameterised trajectory CSV (OBJ3_TP_COLS)."""
    df = pd.DataFrame(rows, columns=OBJ3_TP_COLS)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} waypoints → {path}")


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------

def load_pose_csv(path: str) -> pd.DataFrame:
    """
    Load any assignment-format CSV.
    Returns DataFrame with at minimum: Waypoint_idx, x, y, z, qw, qx, qy, qz.
    """
    df = pd.read_csv(path)
    required = {"Waypoint_idx", "x", "y", "z", "qw", "qx", "qy", "qz"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    return df


def load_obj3_csv(path: str) -> pd.DataFrame:
    """
    Load Objective 3 input CSV (pose + target_speed_mm_s).
    If target_speed_mm_s column is absent, raises ValueError.
    """
    df = load_pose_csv(path)
    if "target_speed_mm_s" not in df.columns:
        raise ValueError("CSV missing required column: target_speed_mm_s")
    return df


def poses_from_df(df: pd.DataFrame):
    """
    Yield (idx, pos, quat_pybullet) tuples from a pose DataFrame.
    pos is metres (m), quat is (qx, qy, qz, qw).
    """
    for _, row in df.iterrows():
        pos  = np.array([row["x"], row["y"], row["z"]])
        quat = csv_quat_to_pybullet(row)
        yield int(row["Waypoint_idx"]), pos, quat
