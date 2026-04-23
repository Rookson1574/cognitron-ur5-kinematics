"""
Objective 2: Continuous IK Path Generation

CLI usage:
    python -m src.objective2.path_following [--input <csv>] [--output-dir <dir>]

If --input is omitted, a default smooth circular path (300 pts, r=15 cm,
centred at [0.5, 0, 0.4]) is generated.

Key requirements:
  - Warm-started IK: previous joint solution seeds the next IK call
  - Manipulability (Yoshikawa) tracked at every waypoint
  - Near-singular waypoints logged and flagged in the CSV
  - DLS fallback when PyBullet IK fails or produces a large joint jump
"""

import argparse
import sys
import warnings
import numpy as np
import pybullet as p
import pybullet_data
from pathlib import Path
from typing import List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.robot import UR5Robot, SINGULARITY_THRESHOLD
from src.common.csv_utils import (
    load_pose_csv,
    save_obj2_csv,
    csv_quat_to_pybullet,
    poses_from_df,
    save_pose_csv,
)
from src.common.visualization import (
    plot_joint_trajectories,
    plot_manipulability,
    VideoWriter,
)
from src.objective2.path_sampler import circle_path


# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

JUMP_THRESHOLD_RAD  = np.radians(20)   # warn if any joint jumps > 20° between steps
DLS_LAMBDA          = 0.05             # DLS damping factor
DLS_MAX_ITER        = 20               # max DLS iterations per waypoint
DLS_POS_TOL         = 5e-4             # 0.5 mm position tolerance for DLS convergence
FRAMES_PER_WAYPOINT = 2               # TinyRenderer frames per waypoint in video


# ──────────────────────────────────────────────────────────────────────────────
# Damped-least-squares IK fallback
# ──────────────────────────────────────────────────────────────────────────────

def _orientation_error(q_cur: np.ndarray, q_tgt: np.ndarray) -> np.ndarray:
    """
    3D angular error [ωx, ωy, ωz] from current to target quaternion.
    Both in PyBullet format (qx, qy, qz, qw).
    Uses the skew-symmetric part of R_error = R_tgt @ R_cur^T.
    """
    R_cur = np.array(p.getMatrixFromQuaternion(q_cur)).reshape(3, 3)
    R_tgt = np.array(p.getMatrixFromQuaternion(q_tgt)).reshape(3, 3)
    R_e = R_tgt @ R_cur.T
    return 0.5 * np.array([R_e[2, 1] - R_e[1, 2],
                            R_e[0, 2] - R_e[2, 0],
                            R_e[1, 0] - R_e[0, 1]])


def dls_ik(
    robot: UR5Robot,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    q_init: np.ndarray,
    lam: float = DLS_LAMBDA,
    max_iter: int = DLS_MAX_ITER,
    pos_tol: float = DLS_POS_TOL,
) -> Tuple[np.ndarray, float, str]:
    """
    Iterative damped-least-squares IK starting from q_init.

    Returns (q, pos_error_m, reason).
    """
    q = q_init.copy()
    for _ in range(max_iter):
        cur_pos, cur_quat = robot.fk(q)
        err_pos = target_pos - cur_pos
        err_ori = _orientation_error(cur_quat, target_quat)
        err = np.concatenate([err_pos, err_ori])

        pos_err = float(np.linalg.norm(err_pos))
        if pos_err < pos_tol:
            return q, pos_err, ""

        J = robot.jacobian(q)
        # Damped pseudoinverse: J^T (J J^T + λ²I)^{-1}
        A = J @ J.T + lam ** 2 * np.eye(6)
        dq = J.T @ np.linalg.solve(A, err)
        q = q + dq
        # Clamp to joint limits
        q = np.clip(q, robot.joint_lower, robot.joint_upper)

    cur_pos, _ = robot.fk(q)
    final_err = float(np.linalg.norm(cur_pos - target_pos))
    if final_err < 2e-3:   # accept up to 2 mm if DLS ran out of iterations
        return q, final_err, ""
    return q, final_err, f"DLS did not converge (residual {final_err*1000:.1f} mm)"


# ──────────────────────────────────────────────────────────────────────────────
# Core path-following solver
# ──────────────────────────────────────────────────────────────────────────────

def solve_path(robot: UR5Robot, df) -> List[dict]:
    """
    Solve IK for every waypoint with warm-starting.

    Strategy:
      1. Try PyBullet's fast IK seeded from previous solution.
      2. If IK fails (bad convergence) OR produces a joint jump > threshold:
         fall back to DLS starting from the same seed.
      3. Record manipulability, is_singular, and any warnings.

    Returns a list of result dicts (one per waypoint).
    """
    # Find a good starting config: run IK from first waypoint using elbow-up
    q_elbow = np.array([0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
    first_row = df.iloc[0]
    first_pos  = np.array([first_row["x"], first_row["y"], first_row["z"]])
    first_quat = csv_quat_to_pybullet(first_row)
    norm = np.linalg.norm(first_quat)
    if norm > 0:
        first_quat /= norm

    q_seed, _, _ = robot.ik(first_pos, first_quat, seed=q_elbow)

    results = []
    n_jumps    = 0
    n_dls      = 0
    n_singular = 0

    for idx, pos, quat_pb in poses_from_df(df):
        # Normalize quaternion (guard against CSV rounding)
        norm = np.linalg.norm(quat_pb)
        if norm > 0:
            quat_pb = quat_pb / norm

        # Recover CSV quaternion for output
        orig = df[df["Waypoint_idx"] == idx].iloc[0]

        row_base = {
            "Waypoint_idx": idx,
            "x": float(pos[0]),
            "y": float(pos[1]),
            "z": float(pos[2]),
            "qw": float(orig["qw"]),
            "qx": float(orig["qx"]),
            "qy": float(orig["qy"]),
            "qz": float(orig["qz"]),
        }

        # ── Primary IK (warm-started) ─────────────────────────────────────
        q_ik, pos_err, reason_ik = robot.ik(pos, quat_pb, seed=q_seed)

        # ── Check for large joint jump ────────────────────────────────────
        jump = float(np.max(np.abs(q_ik - q_seed)))
        used_dls = False

        if reason_ik or jump > JUMP_THRESHOLD_RAD:
            if jump > JUMP_THRESHOLD_RAD:
                n_jumps += 1
                warnings.warn(
                    f"Waypoint {idx}: joint jump {np.degrees(jump):.1f}° "
                    f"(>{np.degrees(JUMP_THRESHOLD_RAD):.0f}°) — switching to DLS",
                    stacklevel=2,
                )
            # DLS fallback
            q_ik, pos_err, reason_dls = dls_ik(robot, pos, quat_pb, q_seed)
            used_dls = True
            n_dls += 1
            if reason_dls:
                warnings.warn(f"Waypoint {idx}: {reason_dls}", stacklevel=2)

        # ── Clamp to limits (safety) ──────────────────────────────────────
        q_ik = np.clip(q_ik, robot.joint_lower, robot.joint_upper)

        # ── Manipulability ────────────────────────────────────────────────
        manip = robot.manipulability(q_ik)
        is_singular = manip < SINGULARITY_THRESHOLD
        if is_singular:
            n_singular += 1
            warnings.warn(
                f"Waypoint {idx}: near-singular (w={manip:.4f} < {SINGULARITY_THRESHOLD})",
                stacklevel=2,
            )

        row_base.update({
            "q1": float(q_ik[0]),
            "q2": float(q_ik[1]),
            "q3": float(q_ik[2]),
            "q4": float(q_ik[3]),
            "q5": float(q_ik[4]),
            "q6": float(q_ik[5]),
            "manipulability": round(manip, 6),
            "is_singular": is_singular,
        })
        results.append(row_base)

        # Update seed: always use the current solution for continuity
        q_seed = q_ik

    print(f"  Joint jumps (>20°): {n_jumps}")
    print(f"  DLS fallbacks:      {n_dls}")
    print(f"  Near-singular:      {n_singular}")
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Video recording
# ──────────────────────────────────────────────────────────────────────────────

def record_video(robot: UR5Robot, results: List[dict], video_path: str):
    cam = dict(distance=1.4, yaw=45, pitch=-30, target=[0.3, 0.0, 0.3])
    q_arr = np.array([[r["q1"], r["q2"], r["q3"], r["q4"], r["q5"], r["q6"]]
                      for r in results])

    with VideoWriter(video_path, fps=30) as vw:
        for q in q_arr:
            robot.set_joints(q)
            for _ in range(FRAMES_PER_WAYPOINT):
                vw.capture_and_add(cam)

    print(f"Video saved → {video_path}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="UR5 continuous IK path following (Objective 2)"
    )
    parser.add_argument(
        "--input", "-i",
        metavar="CSV",
        default=None,
        help="Input CSV (Waypoint_idx, x, y, z, qw, qx, qy, qz). "
             "Omit to use the default circular path.",
    )
    parser.add_argument(
        "--output-dir", "-o",
        metavar="DIR",
        default=None,
        help="Directory for all output files.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip video recording.",
    )
    parser.add_argument(
        "--n-waypoints",
        type=int,
        default=300,
        metavar="N",
        help="Number of waypoints for the default circular path (default: 300).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Output paths ──────────────────────────────────────────────────────
    if args.output_dir:
        out = Path(args.output_dir)
        csv_out     = out / "objective2_joint_trajectory.csv"
        plot_jt_out = out / "objective2_joint_positions.png"
        plot_mw_out = out / "objective2_manipulability.png"
        video_out   = out / "objective2_path_following.mp4"
    else:
        csv_out     = _ROOT / "data"  / "output" / "objective2_joint_trajectory.csv"
        plot_jt_out = _ROOT / "plots" / "objective2_joint_positions.png"
        plot_mw_out = _ROOT / "plots" / "objective2_manipulability.png"
        video_out   = _ROOT / "videos" / "objective2_path_following.mp4"

    # ── Load or generate path ─────────────────────────────────────────────
    if args.input:
        print(f"Loading path from: {args.input}")
        df = load_pose_csv(args.input)
    else:
        print(f"Generating default circular path ({args.n_waypoints} waypoints) …")
        # Need PyBullet for getQuaternionFromEuler in path_sampler
        _tmp_client = p.connect(p.DIRECT)
        df = circle_path(n=args.n_waypoints)
        p.disconnect(_tmp_client)
        gen_path = _ROOT / "data" / "input" / "objective2_circle_path.csv"
        gen_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(gen_path, index=False)
        print(f"Generated path saved → {gen_path}")

    print(f"Path has {len(df)} waypoints.")

    # ── PyBullet setup ────────────────────────────────────────────────────
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot = UR5Robot(client)
    print(f"UR5 loaded (robot_id={robot.robot_id}, ee_link={robot.ee_link})")

    # ── Solve path ────────────────────────────────────────────────────────
    print("Solving IK (warm-started) …")
    results = solve_path(robot, df)

    n_ok  = sum(1 for r in results if r["manipulability"] > 0)
    print(f"Solved {n_ok}/{len(results)} waypoints with positive manipulability.")

    # ── Save CSV ──────────────────────────────────────────────────────────
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    save_obj2_csv(results, str(csv_out))

    # ── Plots ─────────────────────────────────────────────────────────────
    indices = np.array([r["Waypoint_idx"] for r in results])
    q_traj  = np.array([[r["q1"], r["q2"], r["q3"], r["q4"], r["q5"], r["q6"]]
                        for r in results])
    manip   = np.array([r["manipulability"] for r in results])
    is_sing = np.array([r["is_singular"] for r in results], dtype=bool)

    plot_joint_trajectories(
        indices.astype(float), q_traj,
        str(plot_jt_out),
        title="Joint Position Trajectory — Objective 2",
        joint_names=robot.joint_names[:6],
    )
    plot_manipulability(
        indices, manip, is_sing,
        threshold=SINGULARITY_THRESHOLD,
        out_path=str(plot_mw_out),
    )

    # ── Video ─────────────────────────────────────────────────────────────
    if not args.no_video:
        print("Recording video …")
        video_out.parent.mkdir(parents=True, exist_ok=True)
        record_video(robot, results, str(video_out))
    else:
        print("Skipping video (--no-video).")

    p.disconnect()
    print("Done.")


if __name__ == "__main__":
    main()
