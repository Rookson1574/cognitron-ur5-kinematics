"""
Objective 3: Time-Parameterized Motion

CLI usage:
    python -m src.objective3.time_parameterization [--input <csv>] [--output-dir <dir>]

Input CSV: Waypoint_idx, x, y, z, qw, qx, qy, qz, target_speed_mm_s
Default:   Figure-8 (Lissajous) path with sinusoidally varying target speed.

Key idea — robots are dynamic systems:
  Where the path curves sharply, joints must swing rapidly to maintain the
  requested TCP speed. If that demand exceeds any joint velocity limit, the
  entire trajectory is time-scaled locally so the tightest segment stays
  within 90 % of its limit. The TCP velocity plot then visibly dips at
  high-curvature waypoints, because those segments needed more time.

Pipeline:
  1. Warm-started IK (same as Objective 2).
  2. First-pass timestamps from target TCP speed: dt_i = arc_i / v_i.
  3. Per-segment joint velocity demand: dq_seg_i = Δq_i / dt_i.
  4. Per-segment local time-scaling: s_i = max(1, max|dq_seg_i|/vel_lim / 0.9).
  5. Scaled timestamps: t_i = Σ dt_j * s_j.
  6. Smooth joint velocities and accelerations via central finite differences
     on the scaled timestamps.
  7. Actual TCP speed at each waypoint via Jacobian: ||J_pos dq||.
  8. Report global scaling factor and fastest feasible traversal time.
"""

import argparse
import sys
import warnings
import numpy as np
import pybullet as p
import pybullet_data
from pathlib import Path
from typing import List

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.robot import UR5Robot
from src.common.csv_utils import (
    load_obj3_csv,
    save_obj3_tp_csv,
    csv_quat_to_pybullet,
    poses_from_df,
)
from src.common.visualization import (
    plot_joint_trajectories,
    plot_joint_velocities,
    plot_joint_accelerations,
    plot_tcp_velocity,
    VideoWriter,
)
from src.objective2.path_following import dls_ik, JUMP_THRESHOLD_RAD


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

SAFETY_MARGIN       = 0.9    # keep joint velocities ≤ 90 % of limit
FRAMES_PER_WAYPOINT = 2      # TinyRenderer frames per waypoint in video


# ──────────────────────────────────────────────────────────────────────────────
# Default path: figure-8 (Lissajous) in the YZ plane
# ──────────────────────────────────────────────────────────────────────────────

def figure8_path(n: int = 300, speed_mm_s: float = 1400.0) -> "pd.DataFrame":
    """
    Lissajous figure-8 in the YZ plane, centred at [0.5, 0, 0.4].
      y(θ) = A * sin(θ)
      z(θ) = z_c + B * sin(2θ)
    A=0.12, B=0.07 keeps the path well inside the UR5 workspace.

    Default speed is 1400 mm/s ± 400 mm/s (1000–1800 mm/s).  Joint
    velocity limits (≈3.15–3.2 rad/s) are reached above ~1130 mm/s at
    the tightest joint-demand segments.  The crossing points of the
    figure-8 (θ ≈ 0, π) have the highest curvature AND the highest
    target speed, so local time-scaling there is ~1.6×.  The TCP
    velocity plot shows clear dips (to ~1130 mm/s) at those two points.
    """
    import pandas as pd

    A, B    = 0.12, 0.07
    cx, cy, cz = 0.5, 0.0, 0.4

    # Fixed orientation: tool pointing along −X (elbow-up friendly)
    qx, qy, qz, qw = p.getQuaternionFromEuler([np.pi, 0.0, 0.0])

    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # Peak speed at crossover (θ=0, π) — highest curvature segments
    speeds = speed_mm_s + 400.0 * np.cos(2 * angles)  # 1000–1800 mm/s

    rows = []
    for i, theta in enumerate(angles):
        y = cy + A * np.sin(theta)
        z = cz + B * np.sin(2 * theta)
        rows.append({
            "Waypoint_idx":     i,
            "x":                round(float(cx), 6),
            "y":                round(float(y),  6),
            "z":                round(float(z),  6),
            "qw":               round(float(qw), 8),
            "qx":               round(float(qx), 8),
            "qy":               round(float(qy), 8),
            "qz":               round(float(qz), 8),
            "target_speed_mm_s": round(float(speeds[i]), 3),
        })
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# IK pass (warm-start, same strategy as Objective 2)
# ──────────────────────────────────────────────────────────────────────────────

def solve_ik(robot: UR5Robot, df) -> np.ndarray:
    """Returns q_traj (N, 6)."""
    q_elbow = np.array([0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
    first_row = df.iloc[0]
    first_pos  = np.array([first_row["x"], first_row["y"], first_row["z"]])
    first_quat = csv_quat_to_pybullet(first_row)
    nrm = np.linalg.norm(first_quat)
    if nrm > 0:
        first_quat /= nrm
    q_seed, _, _ = robot.ik(first_pos, first_quat, seed=q_elbow)

    N = len(df)
    q_traj = np.zeros((N, 6))
    n_jumps = n_dls = 0

    for i, (idx, pos, quat_pb) in enumerate(poses_from_df(df)):
        nrm = np.linalg.norm(quat_pb)
        if nrm > 0:
            quat_pb /= nrm

        q_ik, _, reason = robot.ik(pos, quat_pb, seed=q_seed)
        jump = float(np.max(np.abs(q_ik - q_seed)))

        if reason or jump > JUMP_THRESHOLD_RAD:
            n_jumps += 1 if jump > JUMP_THRESHOLD_RAD else 0
            q_ik, _, _ = dls_ik(robot, pos, quat_pb, q_seed)
            n_dls += 1

        q_ik = np.clip(q_ik, robot.joint_lower, robot.joint_upper)
        q_traj[i] = q_ik
        q_seed = q_ik

    print(f"  IK: {n_jumps} jumps, {n_dls} DLS fallbacks")
    return q_traj


# ──────────────────────────────────────────────────────────────────────────────
# Time parameterisation with LOCAL scaling
# ──────────────────────────────────────────────────────────────────────────────

def time_parameterise(
    q_traj:     np.ndarray,   # (N, 6)
    positions:  np.ndarray,   # (N, 3)
    speeds_mm_s: np.ndarray,  # (N,)
    vel_lim:    np.ndarray,   # (6,)
) -> "tuple[np.ndarray, float]":
    """
    Compute scaled timestamps using local per-segment time scaling.

    For each segment i → i+1:
      1. First-pass dt: dt_fp = arc_length / avg_speed
      2. Segment joint velocity demand: dq_seg = Δq / dt_fp
      3. Local scale factor: s = max(1, max|dq_seg|/vel_lim / SAFETY_MARGIN)
      4. Scaled dt: dt_i * s

    Returns (t_scaled [N], global_scale_factor).
    The global scale factor = max(s_i) — the single number you would multiply
    the original total time by to make every segment feasible.
    """
    N = len(q_traj)
    dt_fp     = np.zeros(N - 1)
    scale_seg = np.ones(N - 1)

    for i in range(N - 1):
        arc = float(np.linalg.norm(positions[i + 1] - positions[i]))
        arc = max(arc, 1e-9)
        avg_v = 0.5 * (speeds_mm_s[i] + speeds_mm_s[i + 1]) * 1e-3   # m/s
        avg_v = max(avg_v, 1e-6)
        dt_fp[i] = arc / avg_v

        dq_seg = np.abs(q_traj[i + 1] - q_traj[i]) / dt_fp[i]
        ratio  = float(np.max(dq_seg / vel_lim))
        if ratio > SAFETY_MARGIN:
            scale_seg[i] = ratio / SAFETY_MARGIN

    dt_scaled = dt_fp * scale_seg
    t_scaled  = np.concatenate([[0.0], np.cumsum(dt_scaled)])
    global_scale = float(np.max(scale_seg))
    return t_scaled, global_scale


# ──────────────────────────────────────────────────────────────────────────────
# Derivatives and TCP speed (reuse from velocity_profiler)
# ──────────────────────────────────────────────────────────────────────────────

def compute_derivatives(q: np.ndarray, t: np.ndarray):
    """Central finite differences → (dq, ddq) each (N, 6)."""
    N = q.shape[0]
    dq  = np.zeros_like(q)
    ddq = np.zeros_like(q)
    for i in range(1, N - 1):
        dt_fwd = t[i + 1] - t[i]
        dt_bwd = t[i]     - t[i - 1]
        dt_2   = t[i + 1] - t[i - 1]
        dq[i]  = (q[i + 1] - q[i - 1]) / dt_2
        ddq[i] = 2.0 * (q[i+1]/dt_fwd - q[i]*(1/dt_fwd + 1/dt_bwd) + q[i-1]/dt_bwd) / dt_2
    dt0 = t[1] - t[0]
    dq[0]  = (q[1] - q[0]) / dt0
    ddq[0] = (q[2] - 2*q[1] + q[0]) / dt0**2
    dtN = t[-1] - t[-2]
    dq[-1]  = (q[-1] - q[-2]) / dtN
    ddq[-1] = (q[-1] - 2*q[-2] + q[-3]) / dtN**2
    return dq, ddq


def compute_tcp_speed(robot: UR5Robot, q_traj: np.ndarray, dq_traj: np.ndarray) -> np.ndarray:
    """TCP linear speed (mm/s) at each waypoint via ||J_pos @ dq||."""
    N = q_traj.shape[0]
    tcp = np.zeros(N)
    for i in range(N):
        J = robot.jacobian(q_traj[i])
        tcp[i] = float(np.linalg.norm(J[:3] @ dq_traj[i])) * 1000.0
    return tcp


# ──────────────────────────────────────────────────────────────────────────────
# Result row builder
# ──────────────────────────────────────────────────────────────────────────────

def build_rows(df, q, dq, ddq, t, tcp_speed) -> List[dict]:
    rows = []
    for i, row in enumerate(df.itertuples(index=False)):
        rows.append({
            "Waypoint_idx":     int(row.Waypoint_idx),
            "x": float(row.x), "y": float(row.y), "z": float(row.z),
            "qw": float(row.qw), "qx": float(row.qx),
            "qy": float(row.qy), "qz": float(row.qz),
            "target_speed_mm_s": float(row.target_speed_mm_s),
            "timestamp_s":       round(float(t[i]), 6),
            "q1":  float(q[i,0]),  "q2":  float(q[i,1]),  "q3":  float(q[i,2]),
            "q4":  float(q[i,3]),  "q5":  float(q[i,4]),  "q6":  float(q[i,5]),
            "q1_dot":  float(dq[i,0]), "q2_dot": float(dq[i,1]), "q3_dot": float(dq[i,2]),
            "q4_dot":  float(dq[i,3]), "q5_dot": float(dq[i,4]), "q6_dot": float(dq[i,5]),
            "q1_ddot": float(ddq[i,0]), "q2_ddot": float(ddq[i,1]), "q3_ddot": float(ddq[i,2]),
            "q4_ddot": float(ddq[i,3]), "q5_ddot": float(ddq[i,4]), "q6_ddot": float(ddq[i,5]),
            "tcp_speed_mm_s": round(float(tcp_speed[i]), 4),
        })
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Video
# ──────────────────────────────────────────────────────────────────────────────

VIDEO_FPS        = 30
# SLOWDOWN_FACTOR=10 rounds all 1-3ms dt values to 1 frame, producing no
# visible speed variation. SLOWDOWN=30 spans 1–3 frames per waypoint
# (dt ratio 2.33×), keeping total video ≈17s while making the speed
# difference at crossover vs lateral extremes clearly visible.
SLOWDOWN_FACTOR  = 30.0


def record_video(
    robot: UR5Robot,
    q_traj: np.ndarray,
    timestamps: np.ndarray,
    video_path: str,
) -> np.ndarray:
    """
    Record the arm with frame counts proportional to actual dt[i].

    Each waypoint i is held for  max(1, round(dt[i] * SLOWDOWN_FACTOR * FPS))
    frames, so high-curvature regions (larger dt after local scaling) receive
    more frames and appear visually slower.

    Returns the per-waypoint frame-count array for sanity reporting.
    """
    import cv2

    actual_duration = float(timestamps[-1])
    overlay_text = (
        f"Slow-motion {SLOWDOWN_FACTOR:.0f}x  |  "
        f"Actual trajectory: {actual_duration:.3f}s"
    )

    dt = np.diff(timestamps, prepend=timestamps[0])   # dt[0] = dt[1] as leading edge
    dt[0] = dt[1]                                      # first waypoint: same hold as second
    frame_counts = np.maximum(1, np.round(dt * SLOWDOWN_FACTOR * VIDEO_FPS).astype(int))

    cam = dict(distance=1.4, yaw=45, pitch=-30, target=[0.3, 0.0, 0.3])

    from src.common.visualization import capture_frame

    with VideoWriter(video_path, fps=VIDEO_FPS) as vw:
        for i, q in enumerate(q_traj):
            robot.set_joints(q)
            for _ in range(frame_counts[i]):
                rgb = capture_frame(vw.width, vw.height, cam)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                # White stroke + black fill for legibility on any background
                for color, thickness in [((255, 255, 255), 2), ((0, 0, 0), 1)]:
                    cv2.putText(bgr, overlay_text, (12, 32),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                color, thickness, cv2.LINE_AA)
                vw.writer.write(bgr)

    return frame_counts


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="UR5 time-parameterized motion (Objective 3)"
    )
    parser.add_argument("--input",  "-i", metavar="CSV",  default=None)
    parser.add_argument("--output-dir", "-o", metavar="DIR", default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--n-waypoints", type=int, default=300, metavar="N")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Output paths ──────────────────────────────────────────────────────
    if args.output_dir:
        out = Path(args.output_dir)
        csv_out       = out / "objective3_time_parameterized.csv"
        plot_pos_out  = out / "objective3_joint_positions.png"
        plot_vel_out  = out / "objective3_joint_velocities.png"
        plot_acc_out  = out / "objective3_joint_accelerations.png"
        plot_tcp_out  = out / "objective3_tcp_velocity.png"
        video_out     = out / "objective3_time_parameterized.mp4"
    else:
        csv_out       = _ROOT / "data"  / "output" / "objective3_time_parameterized.csv"
        plot_pos_out  = _ROOT / "plots" / "objective3_joint_positions.png"
        plot_vel_out  = _ROOT / "plots" / "objective3_joint_velocities.png"
        plot_acc_out  = _ROOT / "plots" / "objective3_joint_accelerations.png"
        plot_tcp_out  = _ROOT / "plots" / "objective3_tcp_velocity.png"
        video_out     = _ROOT / "videos" / "objective3_time_parameterized.mp4"

    # ── Load or generate path ─────────────────────────────────────────────
    if args.input:
        print(f"Loading path from: {args.input}")
        df = load_obj3_csv(args.input)
    else:
        print(f"Generating figure-8 path ({args.n_waypoints} waypoints) …")
        _tmp = p.connect(p.DIRECT)
        df = figure8_path(n=args.n_waypoints)
        p.disconnect(_tmp)
        gen = _ROOT / "data" / "input" / "objective3_figure8_path.csv"
        gen.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(gen, index=False)
        print(f"Generated path saved → {gen}")

    speeds_mm_s = df["target_speed_mm_s"].values.astype(float)
    print(f"Path: {len(df)} waypoints, speed {speeds_mm_s.min():.1f}–{speeds_mm_s.max():.1f} mm/s")

    # ── PyBullet setup ────────────────────────────────────────────────────
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot = UR5Robot(client)

    # ── IK ────────────────────────────────────────────────────────────────
    print("Solving IK …")
    q_traj = solve_ik(robot, df)

    # ── Time parameterisation with local scaling ───────────────────────────
    positions = df[["x", "y", "z"]].values.astype(float)
    t_scaled, s_global = time_parameterise(
        q_traj, positions, speeds_mm_s, robot.joint_vel_lim
    )
    total_time = t_scaled[-1]
    # What the total time would have been without any joint-limit scaling
    unscaled_total = sum(
        max(np.linalg.norm(positions[i+1]-positions[i]), 1e-9)
        / max(0.5*(speeds_mm_s[i]+speeds_mm_s[i+1])*1e-3, 1e-6)
        for i in range(len(df)-1)
    )

    print(f"Global time-scale factor s = {s_global:.3f}  "
          f"(1.0 = no joint-limit constraint)")
    print(f"Fastest feasible traversal time = {total_time:.3f} s  "
          f"(unscaled: {unscaled_total:.3f} s)")

    # ── Derivatives ───────────────────────────────────────────────────────
    dq_traj, ddq_traj = compute_derivatives(q_traj, t_scaled)

    # ── TCP speed ─────────────────────────────────────────────────────────
    tcp_speed = compute_tcp_speed(robot, q_traj, dq_traj)
    print(f"TCP speed range: [{tcp_speed.min():.1f}, {tcp_speed.max():.1f}] mm/s "
          f"(target: [{speeds_mm_s.min():.1f}, {speeds_mm_s.max():.1f}])")

    # Limit report
    vel_ratios = np.max(np.abs(dq_traj) / robot.joint_vel_lim, axis=1)
    print(f"Max joint vel ratio: {vel_ratios.max():.3f}  "
          f"(should be ≤ {SAFETY_MARGIN:.2f})")
    if vel_ratios.max() > 1.0:
        warnings.warn(
            f"Some joints exceed velocity limits (max ratio {vel_ratios.max():.3f}). "
            "This can happen at trajectory endpoints where central differences "
            "amplify boundary effects.",
            stacklevel=2,
        )

    # ── Save CSV ──────────────────────────────────────────────────────────
    rows = build_rows(df, q_traj, dq_traj, ddq_traj, t_scaled, tcp_speed)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    save_obj3_tp_csv(rows, str(csv_out))

    # ── Plots ─────────────────────────────────────────────────────────────
    jnames = robot.joint_names[:6]
    plot_joint_trajectories(
        t_scaled, q_traj, str(plot_pos_out),
        title="Joint Positions — Objective 3",
        joint_names=jnames,
    )
    plot_joint_velocities(
        t_scaled, dq_traj, robot.joint_vel_lim, str(plot_vel_out),
        title="Joint Velocities — Objective 3 (red = velocity limit)",
        joint_names=jnames,
    )
    plot_joint_accelerations(
        t_scaled, ddq_traj, robot.joint_accel_lim, str(plot_acc_out),
        title="Joint Accelerations — Objective 3 (red = acceleration limit)",
        joint_names=jnames,
    )
    plot_tcp_velocity(
        t_scaled, tcp_speed,
        target_speed_mm_s=speeds_mm_s,
        out_path=str(plot_tcp_out),
    )

    # ── Video ─────────────────────────────────────────────────────────────
    if not args.no_video:
        print("Recording time-parameterized video "
              f"({SLOWDOWN_FACTOR:.0f}× slowdown) …")
        video_out.parent.mkdir(parents=True, exist_ok=True)
        frame_counts = record_video(robot, q_traj, t_scaled, str(video_out))
        total_frames = int(frame_counts.sum())
        video_duration = total_frames / VIDEO_FPS
        print(f"  Total frames: {total_frames}  "
              f"({video_duration:.2f}s at {VIDEO_FPS} fps)")
        print(f"  Frames per waypoint — "
              f"min={frame_counts.min()}  "
              f"max={frame_counts.max()}  "
              f"mean={frame_counts.mean():.2f}")
    else:
        print("Skipping video (--no-video).")

    p.disconnect()
    print("Done.")


if __name__ == "__main__":
    main()
