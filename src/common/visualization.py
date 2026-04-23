"""PyBullet camera / video recording utilities and plot helpers."""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pybullet as p
from pathlib import Path
from typing import List, Optional


# --------------------------------------------------------------------------
# Camera helpers
# --------------------------------------------------------------------------

DEFAULT_CAM = dict(
    distance=1.4,
    yaw=45,
    pitch=-30,
    target=[0.3, 0.0, 0.3],
)


def reset_camera(**kwargs):
    """Reset the PyBullet debug camera. Ignored in DIRECT mode."""
    cfg = {**DEFAULT_CAM, **kwargs}
    try:
        p.resetDebugVisualizerCamera(
            cameraDistance=cfg["distance"],
            cameraYaw=cfg["yaw"],
            cameraPitch=cfg["pitch"],
            cameraTargetPosition=cfg["target"],
        )
    except Exception:
        pass


def capture_frame(width=1280, height=720, cam: Optional[dict] = None) -> np.ndarray:
    """
    Render a camera frame via PyBullet's TinyRenderer.
    Returns (H, W, 3) uint8 RGB array.
    """
    cfg = {**DEFAULT_CAM, **(cam or {})}
    view_matrix = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=cfg["target"],
        distance=cfg["distance"],
        yaw=cfg["yaw"],
        pitch=cfg["pitch"],
        roll=0,
        upAxisIndex=2,
    )
    proj_matrix = p.computeProjectionMatrixFOV(
        fov=60, aspect=width / height,
        nearVal=0.01, farVal=10.0,
    )
    _, _, rgba, _, _ = p.getCameraImage(
        width=width, height=height,
        viewMatrix=view_matrix,
        projectionMatrix=proj_matrix,
        renderer=p.ER_TINY_RENDERER,
    )
    # PyBullet may return a flat 1-D array or a 3-D (H,W,4) array
    img = np.array(rgba, dtype=np.uint8)
    if img.ndim == 1:
        img = img.reshape(height, width, 4)
    return img[:, :, :3]   # drop alpha


# --------------------------------------------------------------------------
# Video writer
# --------------------------------------------------------------------------

class VideoWriter:
    """Records PyBullet frames to an MP4 at 2× speed (as required)."""

    def __init__(self, path: str, fps: int = 30, width: int = 1280, height: int = 720):
        import cv2
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
        self.width  = width
        self.height = height
        self.path   = path
        self._cv2   = cv2

    def add_frame(self, rgb: np.ndarray):
        bgr = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2BGR)
        self.writer.write(bgr)

    def capture_and_add(self, cam: Optional[dict] = None):
        frame = capture_frame(self.width, self.height, cam)
        self.add_frame(frame)

    def close(self):
        self.writer.release()
        print(f"Video saved → {self.path}")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def speedup_video(src: str, dst: str, factor: float = 2.0):
    """Re-encode video at `factor`× speed using OpenCV."""
    import cv2
    cap = cv2.VideoCapture(src)
    fps  = cap.get(cv2.CAP_PROP_FPS) * factor
    w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out  = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    # Write every frame but at double fps → 2× playback speed
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
    cap.release()
    out.release()
    print(f"2× video saved → {dst}")


# --------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------

def plot_reachability_3d(
    reach_pos: np.ndarray,    # (N, 3)
    unreach_pos: np.ndarray,  # (M, 3)
    out_path: str,
    title: str = "UR5 Workspace Reachability",
):
    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection="3d")
    if len(reach_pos):
        ax.scatter(*reach_pos.T, c="green", s=30, alpha=0.7, label=f"Reachable ({len(reach_pos)})")
    if len(unreach_pos):
        ax.scatter(*unreach_pos.T, c="red", s=30, alpha=0.5, marker="x", label=f"Unreachable ({len(unreach_pos)})")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved → {out_path}")


def plot_joint_trajectories(
    times: np.ndarray,           # (T,)
    q_traj: np.ndarray,          # (T, 6)
    out_path: str,
    title: str = "Joint Position Trajectory",
    joint_names: Optional[List[str]] = None,
):
    names = joint_names or [f"J{i}" for i in range(q_traj.shape[1])]
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, name in enumerate(names):
        ax.plot(times, np.degrees(q_traj[:, i]), label=name)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Joint Angle (deg)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved → {out_path}")


def plot_joint_velocities(
    times: np.ndarray,          # (T,)
    dq_traj: np.ndarray,        # (T, 6)  rad/s
    vel_limits: np.ndarray,     # (6,)    rad/s
    out_path: str,
    title: str = "Joint Velocity Trajectory",
    joint_names: Optional[List[str]] = None,
):
    names = joint_names or [f"J{i}" for i in range(dq_traj.shape[1])]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    axes = axes.flatten()
    for i, (name, ax) in enumerate(zip(names, axes)):
        ax.plot(times, np.degrees(dq_traj[:, i]), color=f"C{i}", lw=1.2)
        lim_deg = float(np.degrees(vel_limits[i]))
        ax.axhline( lim_deg, color="red", ls="--", lw=1.0, alpha=0.8, label=f"±{lim_deg:.0f}°/s")
        ax.axhline(-lim_deg, color="red", ls="--", lw=1.0, alpha=0.8)
        ax.set_title(name, fontsize=9)
        ax.set_ylabel("°/s", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
    for ax in axes[4:]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(title)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved → {out_path}")


def plot_joint_accelerations(
    times: np.ndarray,          # (T,)
    ddq_traj: np.ndarray,       # (T, 6)  rad/s²
    accel_limits: np.ndarray,   # (6,)    rad/s²
    out_path: str,
    title: str = "Joint Acceleration Trajectory",
    joint_names: Optional[List[str]] = None,
):
    names = joint_names or [f"J{i}" for i in range(ddq_traj.shape[1])]
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    axes = axes.flatten()
    for i, (name, ax) in enumerate(zip(names, axes)):
        ax.plot(times, np.degrees(ddq_traj[:, i]), color=f"C{i}", lw=1.2)
        lim_deg = float(np.degrees(accel_limits[i]))
        ax.axhline( lim_deg, color="red", ls="--", lw=1.0, alpha=0.8, label=f"±{lim_deg:.0f}°/s²")
        ax.axhline(-lim_deg, color="red", ls="--", lw=1.0, alpha=0.8)
        ax.set_title(name, fontsize=9)
        ax.set_ylabel("°/s²", fontsize=8)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
    for ax in axes[4:]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(title)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved → {out_path}")


def plot_joint_derivatives(
    times: np.ndarray,
    q_traj: np.ndarray,     # (T, 6)
    dq_traj: np.ndarray,    # (T, 6) velocities  (rad/s)
    ddq_traj: np.ndarray,   # (T, 6) accelerations (rad/s²)
    vel_limits: np.ndarray, # (6,)
    out_path: str,
    joint_names: Optional[List[str]] = None,
):
    names = joint_names or [f"J{i}" for i in range(6)]
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    for i, name in enumerate(names):
        axes[0].plot(times, np.degrees(q_traj[:, i]),   label=name)
        axes[1].plot(times, np.degrees(dq_traj[:, i]),  label=name)
        axes[2].plot(times, np.degrees(ddq_traj[:, i]), label=name)

    # Velocity limit lines
    for i in range(6):
        vl = np.degrees(vel_limits[i])
        axes[1].axhline( vl, color="red", lw=0.5, ls="--", alpha=0.6)
        axes[1].axhline(-vl, color="red", lw=0.5, ls="--", alpha=0.6)

    axes[0].set_ylabel("Position (deg)")
    axes[1].set_ylabel("Velocity (deg/s)")
    axes[2].set_ylabel("Acceleration (deg/s²)")
    axes[2].set_xlabel("Time (s)")
    for ax in axes:
        ax.legend(loc="upper right", fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)

    axes[0].set_title("Joint Position / Velocity / Acceleration")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved → {out_path}")


def plot_tcp_velocity(
    times: np.ndarray,
    tcp_vel_mm_s: np.ndarray,
    target_speed_mm_s: Optional[np.ndarray] = None,
    out_path: str = "tcp_velocity.png",
):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(times, tcp_vel_mm_s, label="Actual TCP speed (mm/s)", color="steelblue")
    if target_speed_mm_s is not None:
        ax.plot(times, target_speed_mm_s, label="Target speed (mm/s)", color="orange", ls="--")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("TCP Speed (mm/s)")
    ax.set_title("TCP Linear Velocity Profile")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved → {out_path}")


def plot_manipulability(
    waypoint_indices: np.ndarray,   # (T,)
    manipulability: np.ndarray,     # (T,)
    singular_mask: np.ndarray,      # (T,) bool
    threshold: float,
    out_path: str,
    title: str = "Manipulability Along Path",
):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(waypoint_indices, manipulability, color="steelblue", lw=1.5, label="Yoshikawa index")
    ax.axhline(threshold, color="red", ls="--", lw=1, label=f"Singularity threshold ({threshold:.3f})")
    if singular_mask.any():
        ax.scatter(
            waypoint_indices[singular_mask],
            manipulability[singular_mask],
            color="red", s=20, zorder=5, label=f"Near-singular ({singular_mask.sum()})",
        )
    ax.set_xlabel("Waypoint index")
    ax.set_ylabel("Manipulability w")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Plot saved → {out_path}")
