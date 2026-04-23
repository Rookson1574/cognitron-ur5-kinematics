"""
Objective 1: Workspace Reachability & Kinematic Feasibility

CLI usage:
    python -m src.objective1.reachability [--input <csv>] [--output-dir <dir>]

If --input is omitted, 100 random poses are generated in the bounded workspace
in front of the UR5: x ∈ [0.3,0.7], y ∈ [-0.3,0.3], z ∈ [0.2,0.7].
"""

import argparse
import sys
import numpy as np
import pybullet as p
import pybullet_data
from pathlib import Path

# Make sure repo root is on sys.path when run with -m
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.robot import UR5Robot
from src.common.csv_utils import (
    load_pose_csv,
    save_obj1_csv,
    csv_quat_to_pybullet,
    poses_from_df,
)
from src.common.visualization import (
    plot_reachability_3d,
    VideoWriter,
    capture_frame,
)
from src.objective1.pose_sampler import sample_poses


# ──────────────────────────────────────────────────────────────────────────────
# Validation thresholds
# ──────────────────────────────────────────────────────────────────────────────

POS_TOL_M    = 1e-3          # 1 mm position tolerance for FK verification
ORI_TOL_RAD  = np.radians(1) # 1° orientation tolerance for FK verification

# Frames held per pose in the video (≈ 1 s at 30 fps per waypoint)
FRAMES_PER_POSE = 30
TRANSITION_FRAMES = 15       # short interpolation between poses


# ──────────────────────────────────────────────────────────────────────────────
# Quaternion helpers
# ──────────────────────────────────────────────────────────────────────────────

def quat_angle_diff(q1: np.ndarray, q2: np.ndarray) -> float:
    """
    Angular difference (rad) between two quaternions (qx, qy, qz, qw).
    Normalizes inputs so slightly denormalized quaternions (e.g., from CSV
    rounding) don't inflate the error.  Returns value in [0, π].
    """
    n1 = np.linalg.norm(q1)
    n2 = np.linalg.norm(q2)
    q1 = q1 / n1 if n1 > 0 else q1
    q2 = q2 / n2 if n2 > 0 else q2
    dot = float(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0))
    return 2.0 * np.arccos(dot)


# ──────────────────────────────────────────────────────────────────────────────
# Core analysis
# ──────────────────────────────────────────────────────────────────────────────

def analyse_poses(robot: UR5Robot, df) -> list:
    """
    Run IK + FK verification for every row in the pose DataFrame.

    Returns a list of result dicts (one per pose) with all OBJ1_COLS fields.
    """
    q_seed = robot.home()
    results = []

    for idx, pos, quat_pb in poses_from_df(df):
        row_base = {
            "Waypoint_idx": idx,
            "x": float(pos[0]),
            "y": float(pos[1]),
            "z": float(pos[2]),
        }
        # Recover (qw, qx, qy, qz) for CSV output from original dataframe row
        orig = df[df["Waypoint_idx"] == idx].iloc[0]
        row_base["qw"] = float(orig["qw"])
        row_base["qx"] = float(orig["qx"])
        row_base["qy"] = float(orig["qy"])
        row_base["qz"] = float(orig["qz"])

        # Normalize quaternion so IK and orientation comparison aren't
        # affected by CSV rounding (e.g., 0.707 vs 0.7071068)
        norm = np.linalg.norm(quat_pb)
        if norm > 0:
            quat_pb = quat_pb / norm

        # ── IK ────────────────────────────────────────────────────────────
        q_ik, pos_err, reason_ik = robot.ik(pos, quat_pb, seed=q_seed)

        # ── Joint limit check ─────────────────────────────────────────────
        if not robot.within_limits(q_ik):
            results.append({**row_base, "Reachable": False, "Reason": "joint_limit_violation"})
            continue

        # ── IK convergence check ─────────────────────────────────────────
        if reason_ik:
            results.append({**row_base, "Reachable": False, "Reason": "no_ik_solution"})
            continue

        # ── FK round-trip verification ────────────────────────────────────
        fk_pos, fk_quat = robot.fk(q_ik)
        pos_diff = float(np.linalg.norm(fk_pos - pos))
        ori_diff = quat_angle_diff(fk_quat, quat_pb)

        if pos_diff > POS_TOL_M:
            results.append({**row_base, "Reachable": False, "Reason": "no_ik_solution"})
            continue

        if ori_diff > ORI_TOL_RAD:
            results.append({**row_base, "Reachable": False, "Reason": "no_ik_solution"})
            continue

        results.append({**row_base, "Reachable": True, "Reason": "reachable"})
        q_seed = q_ik   # use last good solution as seed for next pose

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Video recording
# ──────────────────────────────────────────────────────────────────────────────

def _interp_joints(q_a: np.ndarray, q_b: np.ndarray, n: int):
    """Yield n linearly interpolated joint configs from q_a to q_b."""
    for k in range(n):
        t = (k + 1) / n
        yield q_a * (1 - t) + q_b * t


def record_video(robot: UR5Robot, df, results: list, video_path: str):
    """
    Record the arm visiting each reachable pose sequentially.
    Uses TinyRenderer (headless-safe) via VideoWriter.
    """
    reachable_indices = {r["Waypoint_idx"] for r in results if r["Reachable"]}
    if not reachable_indices:
        print("No reachable poses — skipping video.")
        return

    cam = dict(distance=1.4, yaw=45, pitch=-30, target=[0.3, 0.0, 0.3])

    q_current = robot.home()
    robot.set_joints(q_current)

    with VideoWriter(video_path, fps=30) as vw:
        for idx, pos, quat_pb in poses_from_df(df):
            if idx not in reachable_indices:
                continue

            q_target, _, _ = robot.ik(pos, quat_pb, seed=q_current)

            # Transition frames
            for q_t in _interp_joints(q_current, q_target, TRANSITION_FRAMES):
                robot.set_joints(q_t)
                vw.capture_and_add(cam)

            # Hold frames
            robot.set_joints(q_target)
            for _ in range(FRAMES_PER_POSE):
                vw.capture_and_add(cam)

            q_current = q_target

    print(f"Video saved → {video_path}")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="UR5 reachability analysis (Objective 1)"
    )
    parser.add_argument(
        "--input", "-i",
        metavar="CSV",
        default=None,
        help="Input CSV with columns Waypoint_idx,x,y,z,qw,qx,qy,qz. "
             "If omitted, 100 random poses are generated.",
    )
    parser.add_argument(
        "--output-dir", "-o",
        metavar="DIR",
        default=None,
        help="Directory for output files. Defaults to <repo>/data/output and <repo>/plots,videos.",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip video recording (useful for fast debug runs).",
    )
    parser.add_argument(
        "--n-random",
        type=int,
        default=100,
        metavar="N",
        help="Number of random poses to generate when --input is omitted (default: 100).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Resolve output paths ───────────────────────────────────────────
    repo_root = _ROOT
    if args.output_dir:
        out_root = Path(args.output_dir)
        csv_out   = out_root / "objective1_reachability.csv"
        plot_out  = out_root / "objective1_reachability.png"
        video_out = out_root / "objective1_reachability.mp4"
    else:
        csv_out   = repo_root / "data" / "output" / "objective1_reachability.csv"
        plot_out  = repo_root / "plots" / "objective1_reachability.png"
        video_out = repo_root / "videos" / "objective1_reachability.mp4"

    # ── Load or generate poses ─────────────────────────────────────────
    if args.input:
        print(f"Loading poses from: {args.input}")
        df = load_pose_csv(args.input)
    else:
        print(f"No --input provided. Generating {args.n_random} random poses.")
        df = sample_poses(n=args.n_random)
        # Save generated poses so they're reproducible
        gen_path = repo_root / "data" / "input" / "objective1_generated_poses.csv"
        gen_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(gen_path, index=False)
        print(f"Generated poses saved → {gen_path}")

    print(f"Loaded {len(df)} poses.")

    # ── PyBullet setup ─────────────────────────────────────────────────
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot = UR5Robot(client)
    print(f"UR5 loaded (robot_id={robot.robot_id}, ee_link={robot.ee_link})")

    # ── Analyse ────────────────────────────────────────────────────────
    print("Running IK + FK verification …")
    results = analyse_poses(robot, df)

    n_reach   = sum(1 for r in results if r["Reachable"])
    n_unreach = len(results) - n_reach
    print(f"Results: {n_reach} reachable, {n_unreach} unreachable out of {len(results)} poses.")

    # ── Save CSV ───────────────────────────────────────────────────────
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    save_obj1_csv(results, str(csv_out))

    # ── Plot ───────────────────────────────────────────────────────────
    reach_pos   = np.array([[r["x"], r["y"], r["z"]] for r in results if     r["Reachable"]])
    unreach_pos = np.array([[r["x"], r["y"], r["z"]] for r in results if not r["Reachable"]])
    if len(reach_pos) == 0:
        reach_pos = np.empty((0, 3))
    if len(unreach_pos) == 0:
        unreach_pos = np.empty((0, 3))

    plot_reachability_3d(reach_pos, unreach_pos, str(plot_out))

    # ── Video ──────────────────────────────────────────────────────────
    if not args.no_video:
        print("Recording video …")
        video_out.parent.mkdir(parents=True, exist_ok=True)
        record_video(robot, df, results, str(video_out))
    else:
        print("Skipping video (--no-video).")

    p.disconnect()
    print("Done.")


if __name__ == "__main__":
    main()
