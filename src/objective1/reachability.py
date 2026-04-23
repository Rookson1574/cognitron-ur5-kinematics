"""
Objective 1: Workspace Reachability & Kinematic Feasibility

CLI usage:
    python -m src.objective1.reachability [--input <csv>] [--solver {eaik,pybullet}]

If --input is omitted, 100 random poses are generated in the bounded workspace
in front of the UR5: x ∈ [0.3,0.7], y ∈ [-0.3,0.3], z ∈ [0.2,0.7].

Solvers:
  eaik     (default) Analytical IK via EAIK — returns all branches, picks best.
  pybullet Seeded numerical IK via PyBullet — single solution.

Both use the same FK round-trip validation: position < 1 mm, orientation < 1°.
"""

import argparse
import sys
import numpy as np
import pybullet as p
import pybullet_data
from pathlib import Path
from typing import List, Optional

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
)
from src.objective1.pose_sampler import sample_poses


# ──────────────────────────────────────────────────────────────────────────────
# Validation thresholds
# ──────────────────────────────────────────────────────────────────────────────

POS_TOL_M    = 1e-3
ORI_TOL_RAD  = np.radians(1)
FRAMES_PER_POSE   = 30
TRANSITION_FRAMES = 15


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def quat_angle_diff(q1: np.ndarray, q2: np.ndarray) -> float:
    n1, n2 = np.linalg.norm(q1), np.linalg.norm(q2)
    q1 = q1 / n1 if n1 > 0 else q1
    q2 = q2 / n2 if n2 > 0 else q2
    return 2.0 * np.arccos(float(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0)))


def _fk_valid(robot: UR5Robot, q: np.ndarray,
              pos: np.ndarray, quat_pb: np.ndarray) -> bool:
    """Return True if FK on q matches (pos, quat_pb) within thresholds."""
    fk_pos, fk_quat = robot.fk(q)
    return (np.linalg.norm(fk_pos - pos) <= POS_TOL_M and
            quat_angle_diff(fk_quat, quat_pb) <= ORI_TOL_RAD)


# ──────────────────────────────────────────────────────────────────────────────
# Per-pose analysis — EAIK path
# ──────────────────────────────────────────────────────────────────────────────

def _analyse_pose_eaik(
    robot: UR5Robot,
    eaik,            # EAIKSolver instance
    pos: np.ndarray,
    quat_pb: np.ndarray,
    row_base: dict,
) -> dict:
    """
    Classify one pose using EAIK analytical IK.

    Reason codes:
      reachable_eaik_branch_<i>  — branch i (0-indexed) passes FK validation
      joint_limit_violation      — all branches violate joint limits
      eaik_fk_mismatch           — branches exist within limits but none pass FK
      no_ik_solution             — EAIK returned no exact (non-LS) solutions
    """
    branches = eaik.solve_all(pos, quat_pb)

    if not branches:
        return {**row_base, "Reachable": False, "Reason": "no_ik_solution"}

    within_limits = [q for q in branches if robot.within_limits(q)]

    if not within_limits:
        return {**row_base, "Reachable": False, "Reason": "joint_limit_violation"}

    # Try each within-limits branch; accept first that passes FK validation
    for i, q in enumerate(within_limits):
        if _fk_valid(robot, q, pos, quat_pb):
            return {**row_base, "Reachable": True,
                    "Reason": f"reachable_eaik_branch_{i}"}

    # Branches exist within limits but none pass FK — likely URDF/DH mismatch
    return {**row_base, "Reachable": False, "Reason": "eaik_fk_mismatch"}


# ──────────────────────────────────────────────────────────────────────────────
# Per-pose analysis — PyBullet path
# ──────────────────────────────────────────────────────────────────────────────

def _analyse_pose_pybullet(
    robot: UR5Robot,
    pos: np.ndarray,
    quat_pb: np.ndarray,
    q_seed: np.ndarray,
    row_base: dict,
) -> tuple:
    """Returns (result_dict, updated_seed)."""
    q_ik, _, reason_ik = robot.ik(pos, quat_pb, seed=q_seed)

    if not robot.within_limits(q_ik):
        return {**row_base, "Reachable": False, "Reason": "joint_limit_violation"}, q_seed

    if reason_ik:
        return {**row_base, "Reachable": False, "Reason": "no_ik_solution"}, q_seed

    if not _fk_valid(robot, q_ik, pos, quat_pb):
        return {**row_base, "Reachable": False, "Reason": "no_ik_solution"}, q_seed

    return {**row_base, "Reachable": True, "Reason": "reachable_pybullet"}, q_ik


# ──────────────────────────────────────────────────────────────────────────────
# Main analysis loop
# ──────────────────────────────────────────────────────────────────────────────

def analyse_poses(robot: UR5Robot, df, solver: str, eaik=None) -> list:
    """
    Run IK + FK verification for every row in the pose DataFrame.
    solver: 'eaik' or 'pybullet'
    """
    q_seed  = robot.home()
    results = []

    for idx, pos, quat_pb in poses_from_df(df):
        orig = df[df["Waypoint_idx"] == idx].iloc[0]
        row_base = {
            "Waypoint_idx": idx,
            "x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]),
            "qw": float(orig["qw"]), "qx": float(orig["qx"]),
            "qy": float(orig["qy"]), "qz": float(orig["qz"]),
        }

        norm = np.linalg.norm(quat_pb)
        if norm > 0:
            quat_pb = quat_pb / norm

        if solver == "eaik":
            result = _analyse_pose_eaik(robot, eaik, pos, quat_pb, row_base)
            # Update seed from EAIK's best solution for continuity in video
            if result["Reachable"]:
                best = eaik.solve_best(pos, quat_pb, q_seed,
                                       robot.joint_lower, robot.joint_upper)
                if best is not None:
                    q_seed = best
        else:
            result, q_seed = _analyse_pose_pybullet(
                robot, pos, quat_pb, q_seed, row_base)

        results.append(result)

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Comparison summary + side-by-side plot
# ──────────────────────────────────────────────────────────────────────────────

def print_comparison(res_pb: list, res_eaik: list):
    pb_reach   = {r["Waypoint_idx"] for r in res_pb   if r["Reachable"]}
    eaik_reach = {r["Waypoint_idx"] for r in res_eaik if r["Reachable"]}
    eaik_only  = eaik_reach - pb_reach
    pb_only    = pb_reach - eaik_reach
    mismatch   = sum(1 for r in res_eaik if r["Reason"] == "eaik_fk_mismatch")

    # Average branches per reachable EAIK pose (requires re-running solve_all is expensive;
    # count from Reason field: branch index is the number after last '_')
    branch_counts = []
    for r in res_eaik:
        if r["Reachable"] and r["Reason"].startswith("reachable_eaik_branch_"):
            # The branch index in Reason is the FIRST passing branch, not total.
            # We'll just count 1 here — full branch count is printed in the log.
            branch_counts.append(1)

    print()
    print("=" * 52)
    print("  === Objective 1 Reachability Comparison ===")
    print("=" * 52)
    print(f"  PyBullet (seeded IK, 1 solution): {len(pb_reach):3d}/{len(res_pb)}")
    print(f"  EAIK (analytical, all branches):  {len(eaik_reach):3d}/{len(res_eaik)}")
    print(f"  Additional poses EAIK found:       {len(eaik_only):3d}")
    print(f"  Poses PyBullet found EAIK missed:  {len(pb_only):3d}  (ideally 0)")
    print(f"  EAIK FK mismatches (URDF drift):   {mismatch:3d}")
    print("=" * 52)
    print()


def plot_comparison(res_pb: list, res_eaik: list, out_path: str):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    pb_reach_idx   = {r["Waypoint_idx"] for r in res_pb   if r["Reachable"]}
    eaik_reach_idx = {r["Waypoint_idx"] for r in res_eaik if r["Reachable"]}
    eaik_only_idx  = eaik_reach_idx - pb_reach_idx

    def _xyz(results, idx_set):
        pts = [[r["x"], r["y"], r["z"]] for r in results if r["Waypoint_idx"] in idx_set]
        return np.array(pts) if pts else np.empty((0, 3))

    both_reach = _xyz(res_eaik, eaik_reach_idx & pb_reach_idx)
    eaik_only  = _xyz(res_eaik, eaik_only_idx)
    both_unr   = _xyz(res_pb,   {r["Waypoint_idx"] for r in res_pb if not r["Reachable"]} - eaik_reach_idx)

    fig = plt.figure(figsize=(16, 7))

    for col, (title, reach, unreach, extra, extra_label) in enumerate([
        ("PyBullet IK",
         _xyz(res_pb, pb_reach_idx),
         _xyz(res_pb, {r["Waypoint_idx"] for r in res_pb if not r["Reachable"]}),
         np.empty((0, 3)), ""),
        ("EAIK (all branches)",
         _xyz(res_eaik, eaik_reach_idx),
         both_unr,
         eaik_only, f"EAIK-only ({len(eaik_only_idx)})"),
    ]):
        ax = fig.add_subplot(1, 2, col + 1, projection="3d")
        if len(reach):
            ax.scatter(*reach.T, c="green", s=25, alpha=0.7,
                       label=f"Reachable ({len(reach)})")
        if len(unreach):
            ax.scatter(*unreach.T, c="red", s=20, alpha=0.4, marker="x",
                       label=f"Unreachable ({len(unreach)})")
        if len(extra):
            ax.scatter(*extra.T, c="blue", s=40, alpha=0.9, marker="^",
                       label=extra_label)
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
        ax.set_title(title); ax.legend(fontsize=7)

    fig.suptitle("Objective 1: Reachability Comparison", fontsize=13)
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Comparison plot saved → {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Video recording
# ──────────────────────────────────────────────────────────────────────────────

def _interp_joints(q_a, q_b, n):
    for k in range(n):
        t = (k + 1) / n
        yield q_a * (1 - t) + q_b * t


def record_video(robot: UR5Robot, df, results: list, video_path: str,
                 eaik=None):
    """
    Record the arm visiting each reachable pose.
    Uses EAIK's best-to-seed branch when eaik is provided, else PyBullet IK.
    """
    reachable = {r["Waypoint_idx"] for r in results if r["Reachable"]}
    if not reachable:
        print("No reachable poses — skipping video.")
        return

    cam = dict(distance=1.4, yaw=45, pitch=-30, target=[0.3, 0.0, 0.3])
    q_current = robot.home()
    robot.set_joints(q_current)

    with VideoWriter(video_path, fps=30) as vw:
        for idx, pos, quat_pb in poses_from_df(df):
            if idx not in reachable:
                continue
            norm = np.linalg.norm(quat_pb)
            if norm > 0:
                quat_pb = quat_pb / norm

            if eaik is not None:
                q_target = eaik.solve_best(
                    pos, quat_pb, q_current,
                    robot.joint_lower, robot.joint_upper)
                if q_target is None:
                    q_target, _, _ = robot.ik(pos, quat_pb, seed=q_current)
            else:
                q_target, _, _ = robot.ik(pos, quat_pb, seed=q_current)

            for q_t in _interp_joints(q_current, q_target, TRANSITION_FRAMES):
                robot.set_joints(q_t)
                vw.capture_and_add(cam)
            robot.set_joints(q_target)
            for _ in range(FRAMES_PER_POSE):
                vw.capture_and_add(cam)
            q_current = q_target


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="UR5 reachability analysis (Objective 1)"
    )
    parser.add_argument("--input", "-i", metavar="CSV", default=None)
    parser.add_argument("--output-dir", "-o", metavar="DIR", default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--n-random", type=int, default=100, metavar="N")
    parser.add_argument(
        "--solver",
        choices=["eaik", "pybullet"],
        default="eaik",
        help="IK solver: 'eaik' (analytical, default) or 'pybullet' (seeded numerical).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    repo_root = _ROOT

    # ── Output paths ──────────────────────────────────────────────────────
    if args.output_dir:
        out = Path(args.output_dir)
        csv_out   = out / f"objective1_reachability_{args.solver}.csv"
        plot_out  = out / f"objective1_reachability_{args.solver}.png"
        video_out = out / f"objective1_reachability_{args.solver}.mp4"
    else:
        csv_out   = repo_root / "data"   / "output" / f"objective1_reachability_{args.solver}.csv"
        plot_out  = repo_root / "plots"  / f"objective1_reachability_{args.solver}.png"
        video_out = repo_root / "videos" / f"objective1_reachability_{args.solver}.mp4"

    # ── Load / generate poses ─────────────────────────────────────────────
    if args.input:
        print(f"Loading poses from: {args.input}")
        df = load_pose_csv(args.input)
    else:
        print(f"Generating {args.n_random} random poses …")
        df = sample_poses(n=args.n_random)
        gen_path = repo_root / "data" / "input" / "objective1_generated_poses.csv"
        gen_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(gen_path, index=False)
        print(f"Generated poses saved → {gen_path}")

    print(f"Loaded {len(df)} poses. Solver: {args.solver}")

    # ── PyBullet setup ────────────────────────────────────────────────────
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot = UR5Robot(client)

    # ── EAIK setup ────────────────────────────────────────────────────────
    eaik_solver = None
    if args.solver == "eaik":
        print("Loading EAIK solver …")
        from src.common.eaik_solver import EAIKSolver
        eaik_solver = EAIKSolver()

    # ── Single-solver run ─────────────────────────────────────────────────
    print(f"Analysing {len(df)} poses …")
    results = analyse_poses(robot, df, solver=args.solver, eaik=eaik_solver)

    n_reach = sum(1 for r in results if r["Reachable"])
    print(f"Results [{args.solver}]: {n_reach}/{len(results)} reachable")

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    save_obj1_csv(results, str(csv_out))

    reach_pos   = np.array([[r["x"], r["y"], r["z"]] for r in results if     r["Reachable"]]) or np.empty((0,3))
    unreach_pos = np.array([[r["x"], r["y"], r["z"]] for r in results if not r["Reachable"]]) or np.empty((0,3))
    # numpy can't do `or` on arrays; fix:
    reach_pos   = np.array([[r["x"], r["y"], r["z"]] for r in results if     r["Reachable"]])
    unreach_pos = np.array([[r["x"], r["y"], r["z"]] for r in results if not r["Reachable"]])
    if len(reach_pos)   == 0: reach_pos   = np.empty((0, 3))
    if len(unreach_pos) == 0: unreach_pos = np.empty((0, 3))

    plot_reachability_3d(reach_pos, unreach_pos, str(plot_out),
                         title=f"UR5 Reachability [{args.solver}]")

    if not args.no_video:
        video_out.parent.mkdir(parents=True, exist_ok=True)
        record_video(robot, df, results, str(video_out),
                     eaik=eaik_solver if args.solver == "eaik" else None)
    else:
        print("Skipping video (--no-video).")

    p.disconnect()
    print("Done.")


def run_comparison(input_csv: str, output_dir: Optional[str] = None,
                   no_video: bool = True):
    """
    Run both solvers on the same CSV and print comparison + side-by-side plot.
    Called directly (not via CLI) for the comparison workflow.
    """
    repo_root = _ROOT
    out = Path(output_dir) if output_dir else repo_root

    df = load_pose_csv(input_csv)
    print(f"Loaded {len(df)} poses for comparison.")

    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot = UR5Robot(client)

    from src.common.eaik_solver import EAIKSolver
    eaik_solver = EAIKSolver()

    print("Running PyBullet solver …")
    res_pb = analyse_poses(robot, df, solver="pybullet")

    print("Running EAIK solver …")
    res_eaik = analyse_poses(robot, df, solver="eaik", eaik=eaik_solver)

    # Save both CSVs
    pb_csv   = repo_root / "data" / "output" / "objective1_reachability_pybullet.csv"
    eaik_csv = repo_root / "data" / "output" / "objective1_reachability_eaik.csv"
    save_obj1_csv(res_pb,   str(pb_csv))
    save_obj1_csv(res_eaik, str(eaik_csv))

    print_comparison(res_pb, res_eaik)

    cmp_plot = repo_root / "plots" / "objective1_comparison.png"
    plot_comparison(res_pb, res_eaik, str(cmp_plot))

    p.disconnect()
    return res_pb, res_eaik


if __name__ == "__main__":
    main()
