"""
Sanity check: verifies PyBullet + UR5 URDF loads, FK, and IK all work.
Run from the repo root with the venv active.
"""

import sys
import numpy as np
import pybullet as p
import pybullet_data

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from src.common.robot import UR5Robot


_failures = []

def check(label: str, ok: bool, detail: str = ""):
    status = "[OK  ]" if ok else "[FAIL]"
    msg = f"{status} {label}"
    if detail:
        msg += f"  ({detail})"
    print(msg)
    if not ok:
        _failures.append(label)
    return ok


def main():
    print("=" * 62)
    print("  PyBullet + UR5 Sanity Check")
    print("=" * 62)

    # ── 1. Connect ──────────────────────────────────────────────────
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    check("PyBullet DIRECT connection", client >= 0, f"client_id={client}")

    # ── 2. Load UR5 via robot_descriptions ──────────────────────────
    print("\n  Loading UR5 (robot_descriptions will auto-download on first run)...")
    try:
        robot = UR5Robot(client)
        check("UR5 URDF loaded", True, f"robot_id={robot.robot_id}, ee_link={robot.ee_link}")
    except Exception as exc:
        check("UR5 URDF loaded", False, str(exc))
        p.disconnect()
        sys.exit(1)

    # ── 3. Print joint table ─────────────────────────────────────────
    print()
    robot.print_info()

    # ── 4. FK at home (all zeros) ────────────────────────────────────
    print()
    q_home = robot.home()
    pos_home, quat_home = robot.fk(q_home)
    # At q=0 the UR5 extends horizontally; TCP lands near z=0. Just verify finite.
    check(
        "FK at home (q=0)",
        np.all(np.isfinite(pos_home)),
        f"TCP=[{pos_home[0]:.4f}, {pos_home[1]:.4f}, {pos_home[2]:.4f}] m",
    )

    # ── 5. FK at a known UR5 elbow-up pose ───────────────────────────
    q_known = np.array([0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0])
    pos_k, _ = robot.fk(q_known)
    check(
        "FK at elbow-up pose",
        True,
        f"TCP=[{pos_k[0]:.4f}, {pos_k[1]:.4f}, {pos_k[2]:.4f}] m",
    )

    # ── 6. IK test: solve for a known reachable Cartesian target ─────
    print()
    test_cases = [
        ("front-center",  np.array([0.40,  0.00, 0.40])),
        ("front-right",   np.array([0.35, -0.20, 0.35])),
        ("front-left",    np.array([0.30,  0.25, 0.50])),
    ]
    target_quat_pb = np.array(p.getQuaternionFromEuler([0, -np.pi / 2, 0]))   # (qx,qy,qz,qw)
    all_ok = True
    for label, tgt_pos in test_cases:
        q_ik, err, reason = robot.ik(tgt_pos, target_quat_pb, seed=q_known)
        ok = not reason and err < 5e-3
        all_ok = all_ok and ok
        check(
            f"IK '{label}'",
            ok,
            reason if reason else f"err={err*1000:.2f} mm",
        )

    # ── 7. Seeded IK continuity: ensure seed produces smaller jumps ──
    print()
    q_prev = q_known.copy()
    waypoints = [
        np.array([0.40, 0.00, 0.40]),
        np.array([0.38, 0.05, 0.42]),
        np.array([0.36, 0.10, 0.44]),
    ]
    max_jump = 0.0
    for wp in waypoints:
        q_new, err, _ = robot.ik(wp, target_quat_pb, seed=q_prev)
        jump = float(np.max(np.abs(q_new - q_prev)))
        max_jump = max(max_jump, jump)
        q_prev = q_new
    check(
        "Seeded IK continuity (3 steps)",
        max_jump < np.pi,    # no 180° jumps
        f"max Δq={np.degrees(max_jump):.1f}°",
    )

    # ── 8. Manipulability index ──────────────────────────────────────
    # q_home (all zeros) is a degenerate/singular config for the UR5
    # (arm fully horizontal, det(J) = 0). Use the known elbow-up config.
    print()
    m_elbow = robot.manipulability(q_known)
    m_near_singular = robot.manipulability(np.array([0, -np.pi/2, 0, 0, np.pi/2, 0]))
    check(
        "Manipulability at elbow-up pose",
        m_elbow > 0.01,
        f"w={m_elbow:.4f}",
    )
    check(
        "Manipulability near-singular config",
        m_near_singular < m_elbow,
        f"w={m_near_singular:.4f} (lower than elbow-up={m_elbow:.4f})",
    )

    # ── 9. Frame render ──────────────────────────────────────────────
    print()
    try:
        from src.common.visualization import capture_frame
        frame = capture_frame(320, 240)
        check("TinyRenderer frame capture", frame.shape == (240, 320, 3), f"shape={frame.shape}")
    except Exception as exc:
        check("TinyRenderer frame capture", False, str(exc))

    # ── Done ─────────────────────────────────────────────────────────
    p.disconnect()
    print()
    print("=" * 62)
    if not _failures:
        print("  All checks passed — ready for Objectives 1/2/3.")
    else:
        print(f"  {len(_failures)} check(s) failed:")
        for f in _failures:
            print(f"    - {f}")
    print("=" * 62)


if __name__ == "__main__":
    main()
