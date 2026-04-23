"""
Objective 3: TCP Velocity-Profiled Trajectory

CLI usage:
    python -m src.objective3.velocity_profiler [--input <csv>] [--output-dir <dir>]

Input CSV must have columns: Waypoint_idx, x, y, z, qw, qx, qy, qz, target_speed_mm_s
If --input is omitted, the default circular path (300 pts) is generated with a
sinusoidally varying speed profile (25–75 mm/s).

Pipeline:
  1. Warm-started IK for every waypoint (same strategy as Objective 2).
  2. Time-parameterise the trajectory: dt_i = arc_length_i / mean_speed_i.
  3. Compute joint velocities (dq) and accelerations (ddq) via central
     finite differences on the time-stamped joint trajectory.
  4. Compute actual TCP linear speed from the Jacobian: ||J[:3,:] q_dot||.
  5. Check each waypoint against joint velocity and acceleration limits.
  6. Output CSV, three plots, and a video.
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

from src.common.robot import UR5Robot, SINGULARITY_THRESHOLD
from src.common.csv_utils import (
    load_pose_csv,
    load_obj3_csv,
    save_obj3_csv,
    csv_quat_to_pybullet,
    poses_from_df,
)
from src.common.visualization import (
    plot_joint_trajectories,
    plot_joint_derivatives,
    plot_tcp_velocity,
    VideoWriter,
)
from src.objective2.path_sampler import circle_path
from src.objective2.path_following import dls_ik, JUMP_THRESHOLD_RAD


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_SPEED_MM_S  = 50.0      # mm/s used when generating default path
FRAMES_PER_WAYPOINT = 2         # TinyRenderer frames per waypoint in video


# ──────────────────────────────────────────────────────────────────────────────
# Default path generator (circle + speed profile)
# ──────────────────────────────────────────────────────────────────────────────

def default_path_with_speed(n: int = 300):
    """
    Circular path with a sinusoidally varying TCP speed (25–75 mm/s).
    Returns a DataFrame with all OBJ3_COLS fields.
    """
    # Generate geometry using the shared circle sampler
    _tmp = p.connect(p.DIRECT)
    df = circle_path(n=n)
    p.disconnect(_tmp)

    # Add sinusoidal speed profile: 25→75 mm/s over one full revolution
    indices = df["Waypoint_idx"].values
    speeds  = DEFAULT_SPEED_MM_S + 25.0 * np.sin(2 * np.pi * indices / n)
    df["target_speed_mm_s"] = np.round(speeds, 3)
    return df


# ──────────────────────────────────────────────────────────────────────────────
# IK pass (same warm-start strategy as Objective 2)
# ──────────────────────────────────────────────────────────────────────────────

def solve_ik_pass(robot: UR5Robot, df) -> np.ndarray:
    """
    Solve IK for all waypoints with warm-starting.
    Returns q_traj: (N, 6) joint positions in radians.
    """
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
    n_jumps = 0
    n_dls   = 0

    for i, (idx, pos, quat_pb) in enumerate(poses_from_df(df)):
        nrm = np.linalg.norm(quat_pb)
        if nrm > 0:
            quat_pb /= nrm

        q_ik, _, reason = robot.ik(pos, quat_pb, seed=q_seed)
        jump = float(np.max(np.abs(q_ik - q_seed)))

        if reason or jump > JUMP_THRESHOLD_RAD:
            if jump > JUMP_THRESHOLD_RAD:
                n_jumps += 1
                warnings.warn(
                    f"Waypoint {idx}: joint jump {np.degrees(jump):.1f}° → DLS",
                    stacklevel=2,
                )
            q_ik, _, _ = dls_ik(robot, pos, quat_pb, q_seed)
            n_dls += 1

        q_ik = np.clip(q_ik, robot.joint_lower, robot.joint_upper)
        q_traj[i] = q_ik
        q_seed = q_ik

    print(f"  IK: {n_jumps} jumps, {n_dls} DLS fallbacks")
    return q_traj


# ──────────────────────────────────────────────────────────────────────────────
# Time parameterisation
# ──────────────────────────────────────────────────────────────────────────────

def time_parameterise(positions: np.ndarray, speeds_mm_s: np.ndarray) -> np.ndarray:
    """
    Compute timestamps (s) for each waypoint given target TCP speed (mm/s).

    dt_i = arc_length_i_in_m / mean_speed_i_in_m_s
    Arc length is Cartesian distance between consecutive Cartesian positions.
    """
    N = len(positions)
    t = np.zeros(N)
    for i in range(1, N):
        dl_m = float(np.linalg.norm(positions[i] - positions[i - 1]))
        # Guard against zero-length segments
        if dl_m < 1e-9:
            dl_m = 1e-9
        mean_speed_m_s = 0.5 * (speeds_mm_s[i - 1] + speeds_mm_s[i]) * 1e-3
        if mean_speed_m_s < 1e-6:
            mean_speed_m_s = 1e-6
        t[i] = t[i - 1] + dl_m / mean_speed_m_s
    return t


# ──────────────────────────────────────────────────────────────────────────────
# Velocity / acceleration computation (central finite differences)
# ──────────────────────────────────────────────────────────────────────────────

def compute_derivatives(q: np.ndarray, t: np.ndarray):
    """
    Compute dq/dt and d²q/dt² via central finite differences.

    Returns (dq, ddq) each shape (N, 6).
    """
    N = q.shape[0]
    dq  = np.zeros_like(q)
    ddq = np.zeros_like(q)

    # Central differences for interior points
    for i in range(1, N - 1):
        dt_fwd = t[i + 1] - t[i]
        dt_bwd = t[i] - t[i - 1]
        dt_2   = t[i + 1] - t[i - 1]
        # Non-uniform central difference
        dq[i]  = (q[i + 1] - q[i - 1]) / dt_2
        # Second derivative via weighted finite difference
        ddq[i] = 2.0 * (q[i + 1] / dt_fwd - q[i] * (1 / dt_fwd + 1 / dt_bwd) + q[i - 1] / dt_bwd) / dt_2

    # Forward / backward differences at endpoints
    dt0 = t[1] - t[0]
    dq[0]   = (q[1] - q[0]) / dt0
    ddq[0]  = (q[2] - 2 * q[1] + q[0]) / dt0 ** 2

    dtN = t[-1] - t[-2]
    dq[-1]  = (q[-1] - q[-2]) / dtN
    ddq[-1] = (q[-1] - 2 * q[-2] + q[-3]) / dtN ** 2

    return dq, ddq


# ──────────────────────────────────────────────────────────────────────────────
# TCP speed via Jacobian
# ──────────────────────────────────────────────────────────────────────────────

def compute_tcp_speed(robot: UR5Robot, q_traj: np.ndarray, dq_traj: np.ndarray) -> np.ndarray:
    """
    Compute TCP linear speed (mm/s) at each waypoint: ||J_pos @ dq||.
    """
    N = q_traj.shape[0]
    tcp_speed = np.zeros(N)
    for i in range(N):
        J = robot.jacobian(q_traj[i])
        v_tcp = J[:3, :] @ dq_traj[i]   # linear velocity vector (m/s)
        tcp_speed[i] = float(np.linalg.norm(v_tcp)) * 1000.0  # mm/s
    return tcp_speed


# ──────────────────────────────────────────────────────────────────────────────
# Limit checking
# ──────────────────────────────────────────────────────────────────────────────

def check_limits(
    dq: np.ndarray,
    ddq: np.ndarray,
    vel_lim: np.ndarray,
    accel_lim: np.ndarray,
):
    """
    Returns (vel_ok, accel_ok) boolean arrays of shape (N,).
    Logs violations as warnings.
    """
    N = dq.shape[0]
    vel_ok   = np.all(np.abs(dq)  <= vel_lim,   axis=1)
    accel_ok = np.all(np.abs(ddq) <= accel_lim, axis=1)

    n_vel   = int((~vel_ok).sum())
    n_accel = int((~accel_ok).sum())
    if n_vel:
        worst_idx  = int(np.argmax(np.max(np.abs(dq) / vel_lim, axis=1)))
        worst_ratio = float(np.max(np.abs(dq[worst_idx]) / vel_lim))
        warnings.warn(
            f"{n_vel} waypoints exceed velocity limits "
            f"(worst: waypoint {worst_idx}, ratio {worst_ratio:.2f}×)",
            stacklevel=2,
        )
    if n_accel:
        worst_idx   = int(np.argmax(np.max(np.abs(ddq) / accel_lim, axis=1)))
        worst_ratio = float(np.max(np.abs(ddq[worst_idx]) / accel_lim))
        warnings.warn(
            f"{n_accel} waypoints exceed acceleration limits "
            f"(worst: waypoint {worst_idx}, ratio {worst_ratio:.2f}×)",
            stacklevel=2,
        )
    return vel_ok, accel_ok


# ──────────────────────────────────────────────────────────────────────────────
# Assemble result rows
# ──────────────────────────────────────────────────────────────────────────────

def build_rows(df, q_traj, dq_traj, ddq_traj, t, tcp_speed, vel_ok, accel_ok) -> List[dict]:
    rows = []
    for i, orig_row in enumerate(df.itertuples(index=False)):
        q  = q_traj[i]
        dq = dq_traj[i]
        dd = ddq_traj[i]
        rows.append({
            "Waypoint_idx": int(orig_row.Waypoint_idx),
            "x": float(orig_row.x),
            "y": float(orig_row.y),
            "z": float(orig_row.z),
            "qw": float(orig_row.qw),
            "qx": float(orig_row.qx),
            "qy": float(orig_row.qy),
            "qz": float(orig_row.qz),
            "target_speed_mm_s": float(orig_row.target_speed_mm_s),
            "time_s": round(float(t[i]), 6),
            "q1": float(q[0]), "q2": float(q[1]), "q3": float(q[2]),
            "q4": float(q[3]), "q5": float(q[4]), "q6": float(q[5]),
            "dq1": float(dq[0]), "dq2": float(dq[1]), "dq3": float(dq[2]),
            "dq4": float(dq[3]), "dq5": float(dq[4]), "dq6": float(dq[5]),
            "ddq1": float(dd[0]), "ddq2": float(dd[1]), "ddq3": float(dd[2]),
            "ddq4": float(dd[3]), "ddq5": float(dd[4]), "ddq6": float(dd[5]),
            "tcp_speed_mm_s": round(float(tcp_speed[i]), 4),
            "vel_limit_ok":   bool(vel_ok[i]),
            "accel_limit_ok": bool(accel_ok[i]),
        })
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Video
# ──────────────────────────────────────────────────────────────────────────────

VIDEO_FPS       = 30
SLOWDOWN_FACTOR = 30.0


def record_video(
    robot: UR5Robot,
    q_traj: np.ndarray,
    timestamps: np.ndarray,
    video_path: str,
) -> np.ndarray:
    """Proportional frame-per-waypoint video with slowdown overlay."""
    import cv2
    from src.common.visualization import capture_frame

    actual_duration = float(timestamps[-1])
    overlay_text = (
        f"Slow-motion {SLOWDOWN_FACTOR:.0f}x  |  "
        f"Actual trajectory: {actual_duration:.3f}s"
    )
    dt = np.diff(timestamps, prepend=timestamps[0])
    dt[0] = dt[1]
    frame_counts = np.maximum(1, np.round(dt * SLOWDOWN_FACTOR * VIDEO_FPS).astype(int))

    cam = dict(distance=1.4, yaw=45, pitch=-30, target=[0.3, 0.0, 0.3])
    with VideoWriter(video_path, fps=VIDEO_FPS) as vw:
        for i, q in enumerate(q_traj):
            robot.set_joints(q)
            for _ in range(frame_counts[i]):
                rgb = capture_frame(vw.width, vw.height, cam)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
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
        description="UR5 TCP velocity-profiled trajectory (Objective 3)"
    )
    parser.add_argument(
        "--input", "-i",
        metavar="CSV",
        default=None,
        help="Input CSV with columns: Waypoint_idx, x, y, z, qw, qx, qy, qz, "
             "target_speed_mm_s. Omit to use the default sinusoidal-speed circle.",
    )
    parser.add_argument(
        "--output-dir", "-o",
        metavar="DIR",
        default=None,
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
    )
    parser.add_argument(
        "--n-waypoints",
        type=int,
        default=300,
        metavar="N",
        help="Number of waypoints for the default path (default: 300).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Output paths ──────────────────────────────────────────────────────
    if args.output_dir:
        out = Path(args.output_dir)
        csv_out      = out / "objective3_velocity_trajectory.csv"
        plot_jt_out  = out / "objective3_joint_derivatives.png"
        plot_tcp_out = out / "objective3_tcp_velocity.png"
        video_out    = out / "objective3_velocity_profiled.mp4"
    else:
        csv_out      = _ROOT / "data"  / "output" / "objective3_velocity_trajectory.csv"
        plot_jt_out  = _ROOT / "plots" / "objective3_joint_derivatives.png"
        plot_tcp_out = _ROOT / "plots" / "objective3_tcp_velocity.png"
        video_out    = _ROOT / "videos" / "objective3_velocity_profiled.mp4"

    # ── Load or generate path ─────────────────────────────────────────────
    if args.input:
        print(f"Loading path from: {args.input}")
        df = load_obj3_csv(args.input)
    else:
        print(f"Generating default sinusoidal-speed circular path ({args.n_waypoints} wpts) …")
        df = default_path_with_speed(n=args.n_waypoints)
        gen_path = _ROOT / "data" / "input" / "objective3_circle_speed_path.csv"
        gen_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(gen_path, index=False)
        print(f"Generated path saved → {gen_path}")

    print(f"Path has {len(df)} waypoints.")
    speeds_mm_s = df["target_speed_mm_s"].values.astype(float)
    print(f"Speed range: [{speeds_mm_s.min():.1f}, {speeds_mm_s.max():.1f}] mm/s")

    # ── PyBullet setup ────────────────────────────────────────────────────
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot = UR5Robot(client)
    print(f"UR5 loaded (robot_id={robot.robot_id}, ee_link={robot.ee_link})")

    # ── IK pass ───────────────────────────────────────────────────────────
    print("Solving IK (warm-started) …")
    q_traj = solve_ik_pass(robot, df)

    # ── Time parameterisation ─────────────────────────────────────────────
    positions = df[["x", "y", "z"]].values.astype(float)
    t = time_parameterise(positions, speeds_mm_s)
    duration = t[-1]
    print(f"Total trajectory duration: {duration:.2f} s "
          f"({duration / 60:.2f} min) at given speeds.")

    # ── Velocities and accelerations ──────────────────────────────────────
    print("Computing joint derivatives …")
    dq_traj, ddq_traj = compute_derivatives(q_traj, t)

    # ── TCP speed ─────────────────────────────────────────────────────────
    print("Computing TCP speed via Jacobian …")
    tcp_speed = compute_tcp_speed(robot, q_traj, dq_traj)

    # ── Limit checks ──────────────────────────────────────────────────────
    vel_ok, accel_ok = check_limits(
        dq_traj, ddq_traj, robot.joint_vel_lim, robot.joint_accel_lim
    )
    n_vel_fail   = int((~vel_ok).sum())
    n_accel_fail = int((~accel_ok).sum())
    print(f"Velocity limit violations:     {n_vel_fail}/{len(df)}")
    print(f"Acceleration limit violations: {n_accel_fail}/{len(df)}")
    print(f"TCP speed range: [{tcp_speed.min():.1f}, {tcp_speed.max():.1f}] mm/s "
          f"(target: [{speeds_mm_s.min():.1f}, {speeds_mm_s.max():.1f}])")

    # ── Build result rows and save CSV ────────────────────────────────────
    rows = build_rows(df, q_traj, dq_traj, ddq_traj, t, tcp_speed, vel_ok, accel_ok)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    save_obj3_csv(rows, str(csv_out))

    # ── Plots ─────────────────────────────────────────────────────────────
    plot_joint_derivatives(
        t, q_traj, dq_traj, ddq_traj,
        robot.joint_vel_lim,
        str(plot_jt_out),
        joint_names=robot.joint_names[:6],
    )
    plot_tcp_velocity(
        t, tcp_speed,
        target_speed_mm_s=speeds_mm_s,
        out_path=str(plot_tcp_out),
    )

    # ── Video ─────────────────────────────────────────────────────────────
    if not args.no_video:
        print(f"Recording time-parameterized video ({SLOWDOWN_FACTOR:.0f}× slowdown) …")
        video_out.parent.mkdir(parents=True, exist_ok=True)
        fc = record_video(robot, q_traj, t, str(video_out))
        total_frames = int(fc.sum())
        print(f"  Total frames: {total_frames}  ({total_frames/VIDEO_FPS:.2f}s at {VIDEO_FPS} fps)")
        print(f"  Frames per waypoint — min={fc.min()}  max={fc.max()}  mean={fc.mean():.2f}")
    else:
        print("Skipping video (--no-video).")

    p.disconnect()
    print("Done.")


if __name__ == "__main__":
    main()
