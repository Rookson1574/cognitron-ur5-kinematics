"""UR5 robot wrapper: FK, seeded IK, Jacobian, manipulability."""

import numpy as np
import pybullet as p
import pybullet_data
from typing import Optional, Tuple


# UR5 specs from datasheet (used as fallback if URDF limits are zero)
_UR5_VEL_LIMITS  = np.array([3.927, 3.927, 3.927, 3.927, 3.927, 3.927])  # rad/s
_UR5_ACCEL_LIMITS = np.array([8.0,   8.0,   8.0,   8.0,   8.0,   8.0])   # rad/s²

SINGULARITY_THRESHOLD = 0.04   # manipulability index below this → near-singular


class UR5Robot:
    """
    Thin PyBullet wrapper for UR5.

    Joint convention: indices 0-5 correspond to
    shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3.

    Quaternion convention (internal): PyBullet order (qx, qy, qz, qw).
    Use csv_utils to convert from assignment CSV order (qw, qx, qy, qz).
    """

    def __init__(self, client_id: int, base_position=(0, 0, 0), base_orientation=(0, 0, 0, 1)):
        self.client = client_id
        self.robot_id = self._load_urdf(base_position, base_orientation)
        self._discover_joints()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_urdf(self, base_pos, base_orn) -> int:
        from robot_descriptions.loaders.pybullet import load_robot_description
        rid = load_robot_description(
            "ur5_description",
            basePosition=base_pos,
            baseOrientation=base_orn,
        )
        return rid

    def _discover_joints(self):
        """Populate revolute joint indices, limits, and EE link index."""
        n = p.getNumJoints(self.robot_id)
        self.revolute_indices = []
        self.joint_names = []

        for i in range(n):
            info = p.getJointInfo(self.robot_id, i)
            if info[2] == p.JOINT_REVOLUTE:
                self.revolute_indices.append(i)
                self.joint_names.append(info[1].decode())

        # UR5 has exactly 6 arm joints
        self.arm_indices = self.revolute_indices[:6]
        self.n_dof = 6

        # Joint limits from URDF
        lower, upper, vel = [], [], []
        for j in self.arm_indices:
            info = p.getJointInfo(self.robot_id, j)
            lo, hi, v = info[8], info[9], info[11]
            lower.append(lo if lo < hi else -2 * np.pi)
            upper.append(hi if lo < hi else  2 * np.pi)
            vel.append(v if v > 0 else _UR5_VEL_LIMITS[len(vel)])
        self.joint_lower    = np.array(lower)
        self.joint_upper    = np.array(upper)
        self.joint_vel_lim  = np.array(vel)
        self.joint_accel_lim = _UR5_ACCEL_LIMITS.copy()

        # End-effector: last link before a fixed end joint, or fallback to last joint
        self.ee_link = self._find_ee_link()

    def _find_ee_link(self) -> int:
        """Return the link index for tool0 / ee_link, or last joint index."""
        n = p.getNumJoints(self.robot_id)
        preferred = {"tool0", "ee_link", "wrist_3_link"}
        # Search in reverse so we get the outermost match first
        for i in range(n - 1, -1, -1):
            info = p.getJointInfo(self.robot_id, i)
            link_name = info[12].decode()
            if link_name in preferred:
                return i
        return n - 1  # fallback

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def set_joints(self, q: np.ndarray):
        """Direct state reset — no physics integration."""
        for idx, joint in enumerate(self.arm_indices):
            p.resetJointState(self.robot_id, joint, float(q[idx]))

    def get_joints(self) -> np.ndarray:
        states = [p.getJointState(self.robot_id, j) for j in self.arm_indices]
        return np.array([s[0] for s in states])

    # ------------------------------------------------------------------
    # Kinematics
    # ------------------------------------------------------------------

    def fk(self, q: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Forward kinematics.
        Returns (pos [3], quat_pybullet [4]) where quat = (qx, qy, qz, qw).
        """
        if q is not None:
            self.set_joints(q)
        state = p.getLinkState(self.robot_id, self.ee_link, computeForwardKinematics=True)
        pos  = np.array(state[4])
        quat = np.array(state[5])   # PyBullet: (qx, qy, qz, qw)
        return pos, quat

    def ik(
        self,
        target_pos: np.ndarray,
        target_quat: np.ndarray,       # (qx, qy, qz, qw) PyBullet convention
        seed: Optional[np.ndarray] = None,
        max_iter: int = 300,
        tol: float = 1e-5,
    ) -> Tuple[Optional[np.ndarray], float, str]:
        """
        Seeded IK solver.

        Args:
            target_pos:  Desired TCP position (m).
            target_quat: Desired TCP orientation as (qx, qy, qz, qw).
            seed:        Starting joint config — MUST be provided for Obj 2
                         to enforce continuity (no frame-by-frame resets).
            max_iter:    IK iterations.
            tol:         Position residual tolerance (m).

        Returns:
            (q, pos_error_m, reason)
            reason is "" on success, or a description of the failure.
        """
        if seed is not None:
            self.set_joints(seed)

        # PyBullet's null-space IK (lowerLimits/upperLimits/restPoses variant)
        # uses a secondary objective that trades off Cartesian accuracy for
        # joint-space proximity, causing cm-level errors. Use the simple
        # Jacobian IK instead — seed the robot state for continuity, then
        # validate limits manually after.
        q_raw = p.calculateInverseKinematics(
            self.robot_id,
            self.ee_link,
            target_pos.tolist(),
            target_quat.tolist(),
            maxNumIterations=max_iter,
            residualThreshold=tol,
        )

        q = np.array(q_raw[:self.n_dof])

        # FK validation
        fk_pos, fk_quat = self.fk(q)
        err = float(np.linalg.norm(fk_pos - target_pos))

        if not self.within_limits(q):
            return q, err, "joint limit violation"
        if err > 1e-3:   # > 1 mm residual
            return q, err, f"IK did not converge (residual {err*1000:.1f} mm)"
        return q, err, ""

    def within_limits(self, q: np.ndarray) -> bool:
        return bool(np.all(q >= self.joint_lower) and np.all(q <= self.joint_upper))

    # ------------------------------------------------------------------
    # Jacobian & Manipulability
    # ------------------------------------------------------------------

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """Return 6×6 geometric Jacobian [linear; angular] at q."""
        self.set_joints(q)
        # calculateJacobian requires positions for EVERY joint (including fixed),
        # not just the 6 arm joints.
        # calculateJacobian wants positions for every DOF (not every joint).
        # Fixed joints contribute 0 DOF, so we only include non-fixed joints.
        dof_joints = [
            i for i in range(p.getNumJoints(self.robot_id))
            if p.getJointInfo(self.robot_id, i)[2] != p.JOINT_FIXED
        ]
        dof_q    = [p.getJointState(self.robot_id, i)[0] for i in dof_joints]
        zero_dof = [0.0] * len(dof_q)
        jac_t, jac_r = p.calculateJacobian(
            self.robot_id,
            self.ee_link,
            [0.0, 0.0, 0.0],
            dof_q,
            zero_dof,
            zero_dof,
        )
        # Map arm joints to their column index in the DOF-only Jacobian
        arm_cols = [dof_joints.index(j) for j in self.arm_indices]
        Jt = np.array(jac_t)[:, arm_cols]   # (3, 6)
        Jr = np.array(jac_r)[:, arm_cols]   # (3, 6)
        return np.vstack([Jt, Jr])           # (6, 6)

    def manipulability(self, q: np.ndarray) -> float:
        """Yoshikawa index w = sqrt(det(J J^T)). Near 0 → singularity."""
        J   = self.jacobian(q)
        val = np.linalg.det(J @ J.T)
        return float(np.sqrt(max(val, 0.0)))

    def is_singular(self, q: np.ndarray) -> bool:
        return self.manipulability(q) < SINGULARITY_THRESHOLD

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def home(self) -> np.ndarray:
        """A safe home configuration (all joints zero)."""
        return np.zeros(self.n_dof)

    def print_info(self):
        print(f"UR5 robot_id : {self.robot_id}")
        print(f"EE link index: {self.ee_link}")
        print(f"Arm joints   : {self.arm_indices}")
        print(f"Joint names  : {self.joint_names[:6]}")
        header = f"{'Joint':<5} {'Name':<22} {'Lower':>8} {'Upper':>8} {'MaxVel':>8}"
        print(header)
        print("-" * len(header))
        for i, (name, lo, hi, v) in enumerate(
            zip(self.joint_names[:6], self.joint_lower, self.joint_upper, self.joint_vel_lim)
        ):
            print(f"  {i:<3} {name:<22} {lo:8.3f} {hi:8.3f} {v:8.3f}")
