"""
EAIK analytical IK solver wrapper for the UR5.

EAIK uses wrist_3_link as its end-effector, while our PyBullet setup uses
tool0 (joint 8), which has a fixed offset from wrist_3_link:
    xyz="0 0.0823 0", rpy="-π/2 0 0"

All public methods accept/return poses in the tool0 frame (matching the
rest of the codebase). The wrist-to-tool0 transform is applied internally
before calling EAIK, so PyBullet FK validation remains consistent.
"""

import numpy as np
import pybullet as p
from typing import List, Optional


# Fixed transform: tool0 expressed in wrist_3_link frame (from URDF)
# joint "wrist_3_link-tool0_fixed_joint": xyz="0 0.0823 0", rpy="-π/2 0 0"
def _build_tool0_in_wrist() -> np.ndarray:
    R = np.array(p.getMatrixFromQuaternion(
        p.getQuaternionFromEuler([-np.pi / 2, 0.0, 0.0])
    )).reshape(3, 3)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3]  = [0.0, 0.0823, 0.0]
    return T


def _pos_quat_to_T(pos: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """Build a 4×4 homogeneous matrix from position and (qx,qy,qz,qw) quaternion."""
    R = np.array(p.getMatrixFromQuaternion(quat_xyzw.tolist())).reshape(3, 3)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3]  = pos
    return T


class EAIKSolver:
    """
    Thin wrapper around eaik.IK_URDF.UrdfRobot for the UR5.

    Two coordinate-frame adjustments are applied before calling EAIK:

    1. tool0 → wrist_3_link offset
       EAIK's EE is wrist_3_link; PyBullet uses tool0 (82.3 mm offset,
       rpy=[-π/2, 0, 0]).  We back-transform through inv(T_tool0_in_wrist).

    2. EAIK wrist frame vs PyBullet wrist frame (Ry(180°) difference)
       EAIK's wrist_3_link orientation frame is rotated Ry(180°) relative
       to PyBullet's wrist_3_link frame.  Appending Ry(180°) to the wrist
       target corrects this so PyBullet FK at tool0 matches the input target
       to < 0.001 mm and < 0.001° after EAIK IK.
    """

    # Ry(180°): x→-x, y→y, z→-z
    _Ry180 = np.diag([-1.0, 1.0, -1.0, 1.0])

    def __init__(self):
        from eaik.IK_URDF import UrdfRobot
        import robot_descriptions.ur5_description as _ur5
        self._bot = UrdfRobot(_ur5.URDF_PATH, [])
        self._T_tool0_in_wrist = _build_tool0_in_wrist()
        self._T_inv = np.linalg.inv(self._T_tool0_in_wrist)

    def _tool0_to_eaik_wrist(self, T_tool0: np.ndarray) -> np.ndarray:
        """
        Convert a tool0-frame 4×4 target to the frame EAIK expects for IK.
        T_eaik_target = T_tool0 @ inv(T_tool0_in_wrist) @ Ry(180°)
        """
        return T_tool0 @ self._T_inv @ self._Ry180

    def solve_all(
        self,
        pos: np.ndarray,
        quat_xyzw: np.ndarray,
    ) -> List[np.ndarray]:
        """
        Return all non-least-squares analytical IK branches for the given
        tool0-frame pose.

        Args:
            pos:       TCP position (m), shape (3,).
            quat_xyzw: TCP orientation (qx, qy, qz, qw).

        Returns:
            List of (6,) joint arrays.  Empty if no exact solution exists.
        """
        T_tool0  = _pos_quat_to_T(pos, quat_xyzw)
        T_wrist  = self._tool0_to_eaik_wrist(T_tool0)
        sol      = self._bot.IK(T_wrist)
        branches = []
        for i in range(sol.num_solutions()):
            if not sol.is_LS[i]:
                branches.append(sol.Q[i].copy())
        return branches

    def solve_best(
        self,
        pos: np.ndarray,
        quat_xyzw: np.ndarray,
        seed: np.ndarray,
        joint_lower: np.ndarray,
        joint_upper: np.ndarray,
    ) -> Optional[np.ndarray]:
        """
        Return the joint solution (within limits) closest to seed in L2 joint space.
        Returns None if no within-limits solution exists.
        """
        branches = self.solve_all(pos, quat_xyzw)
        best_q    = None
        best_dist = np.inf
        for q in branches:
            if np.all(q >= joint_lower) and np.all(q <= joint_upper):
                d = float(np.linalg.norm(q - seed))
                if d < best_dist:
                    best_dist = d
                    best_q = q.copy()
        return best_q
