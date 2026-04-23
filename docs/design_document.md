# Design Document — Robotics Simulation Assignment (Cognitron)

**Candidate:** Rookson Kaliparambil Wilson
**Date:** 23 April 2026
**Stack:** Python 3.12 · PyBullet · EAIK · NumPy/SciPy · Matplotlib

## 1. Overview & Design Philosophy

The assignment asks for three distinct robot-kinematics capabilities on a 6-DOF manipulator: workspace reachability analysis, continuous IK path generation, and time-parameterized motion with dynamic limits. Rather than treating these as three independent scripts, I built a shared-utility architecture with a thin `UR5Robot` wrapper (`src/common/robot.py`) that centralises URDF loading, forward kinematics, Jacobian computation, manipulability, and joint-limit enforcement. Each objective is a CLI pipeline that consumes this common layer and produces structured outputs.

The guiding constraint throughout was that Cognitron will test the code against their own pregenerated CSVs. Every pipeline therefore accepts an `--input` CSV and produces outputs in the exact schema specified by the assignment — no hardcoded paths, no assumptions about which poses will be tested.

**Robot choice.** UR5 was selected because it matches the 6-DOF spec exactly and is an industry-standard manipulator. It is loaded via the `robot_descriptions` Python package, which auto-fetches the official URDF on first use — avoiding xacro conversion issues seen with ROS-packaged variants.

**Simulator choice.** PyBullet was selected over Isaac Sim for this 24-hour window. The assignment rewards completeness of the kinematic pipeline, not rendering fidelity. PyBullet launches in under a second and exposes direct access to IK, Jacobians, and joint state, giving a much tighter iterate-debug loop than Isaac Sim's ~60 s cold start. For production sim-to-real workflows where rendering and contact dynamics matter, Isaac Sim (which I work in via TheRoboCademy bootcamp under Dr. Lentin Joseph) would be the correct choice.

**IK solver choice.** Two solvers are used: EAIK (analytical, for Objective 1 reachability) and PyBullet's iterative Jacobian-based IK (for Objectives 2 and 3 where warm-starting preserves continuity). Section 5 explains this split.

## 2. Objective 1 — Workspace Reachability & Kinematic Feasibility

**Approach.** A bounded 3-D task-space region (x ∈ [0.3, 0.7], y ∈ [−0.3, 0.3], z ∈ [0.2, 0.7]) is either read from an input CSV or sampled from scratch. Random orientations use Shoemake's method to ensure a uniform distribution on SO(3).

The pipeline supports two interchangeable solvers via `--solver {eaik, pybullet}`:

- **EAIK (default):** Analytical IK via subproblem decomposition. Returns all valid solution branches (up to 8 for a 6R wrist-partitioned arm). A pose is reachable if any branch satisfies joint limits and passes FK round-trip validation (position error < 1 mm, orientation error < 1°).
- **PyBullet:** Iterative Jacobian IK seeded from home configuration. Returns a single solution per pose.

**Results on 100 random poses.**

| Metric | Value |
|---|---|
| PyBullet (single seeded solution) | 61 / 100 reachable |
| EAIK (all analytical branches) | 96 / 100 reachable |
| Additional poses EAIK found | 35 |
| Poses PyBullet found that EAIK missed | 0 |
| EAIK FK-mismatches (after frame fix) | 0 |
| Avg within-limit branches per reachable pose | 7.44 (of 8 theoretical) |
| Branch-count distribution | 82 poses → 8 branches, 13 → 4, 1 → 6 |

**Interpretation.** The 35-pose gap is the cost of using a single-solution iterative solver. PyBullet's seeded IK picks the solution nearest the home configuration, which often violates wrist-joint limits on orientations that a different branch could satisfy. EAIK's completeness means the reachability map is less sensitive to the choice of seed — a property that matters when building tools workcell designers will query. PyBullet found zero poses EAIK missed, confirming both solvers are correct within their scope; EAIK is strictly more complete.

**Why regions are unreachable even for EAIK.** The remaining 4 unreachable poses are cases where all 8 analytical branches violate joint limits, or the pose lies outside the physical workspace. For a 6-DOF serial arm, position and orientation must be achievable by a single joint vector — there is no redundant null-space (a 7-DOF arm would have one), so orientation and position compete for the same DOF budget.

## 3. Objective 2 — Continuous IK Path Generation

**Approach.** Inverse kinematics generally has multiple valid solutions per target pose. A naïve solve-each-point-independently approach causes solution flipping — the elbow or wrist suddenly inverts between waypoints, producing discontinuous joint trajectories.

The pipeline enforces continuity by seeded (warm-started) IK using PyBullet: each IK call uses the previous waypoint's joint solution as its starting guess. The iterative solver converges to the solution nearest the seed, preserving continuity. EAIK is not used here — returning all 8 branches and picking the nearest-to-seed would work but adds per-waypoint branch-selection logic with no benefit over warm-started iterative IK for smooth paths.

**Singularity handling.** At each waypoint the Yoshikawa manipulability index w = √det(J · Jᵀ) is computed from the geometric Jacobian. Near-singular waypoints (w < 0.04) are flagged. A damped least-squares (DLS) fallback activates if PyBullet's default IK produces a joint jump larger than 20°.

**Results on the default 300-waypoint circular path** (YZ plane, 15 cm radius, centred at [0.5, 0, 0.4]):

- Max joint jump between consecutive waypoints: **0.46°** (threshold 20°)
- Manipulability range: **0.076 to 0.085** — comfortably non-singular throughout
- DLS fallbacks used: **0** — warm-started solver handled everything cleanly

Joint-angle-vs-time plots show smooth continuous curves with no visible discontinuities.

## 4. Objective 3 — Time-Parameterized Motion

**Approach.** Objectives 1 and 2 treat the robot as a kinematic chain. Objective 3 acknowledges it as a dynamic system with velocity and acceleration limits enforced by physical actuators.

The pipeline:
1. Runs seeded PyBullet IK (inherits Objective 2's continuity)
2. Computes arc length between consecutive TCP positions, then timestamps from per-waypoint target speed: t[i+1] = t[i] + Δs[i] / v[i]
3. Numerically differentiates for joint velocity, then again for acceleration
4. Compares |q̇| against URDF velocity limits. If any joint exceeds its limit, computes a global time-scaling factor s ≥ 1 such that max(|q̇| / q̇_limit) = 0.9 (10% safety margin)
5. Recomputes velocities and accelerations under the scaled timeline

**Results on a figure-8 path with target speeds 1000–1800 mm/s:**

- Global time-scaling factor: **1.213**
- Max joint velocity ratio after scaling: **exactly 0.900** — binding constraint holds at the safety margin
- TCP speed dips up to **316 mm/s below demanded speed** at figure-8 crossover points

**Why TCP speed dips matter.** At crossover points the path has both high curvature and high commanded speed. High curvature requires rapid orientation change, forcing large joint velocities. Since the commanded speed was already near joint limits, the system has no headroom and must slow down. This is correct behaviour — the plot is visual evidence that the pipeline respects dynamic feasibility, not just geometric feasibility.

**Video recording note.** The actual trajectory executes in ~0.6 s. To make speed variation humanly observable, the simulation video is recorded with a 30× slow-motion factor (duration ~17 s). Frames-per-waypoint are proportional to dt, so high-curvature waypoints hold for 3 frames while crossover waypoints hold for 1. Overlay text indicates the slowdown factor.

## 5. Key Implementation Notes & Bug Fixes

**EAIK ↔ PyBullet frame alignment.** EAIK parses the URDF directly and internally represents the kinematic chain with its own conventions, which differ from PyBullet's in two ways: (a) EAIK's end-effector frame is wrist_3_link while PyBullet's is tool0 (82.3 mm further out with a −90° X rotation), and (b) EAIK's wrist_3_link orientation is rotated 180° about Y relative to PyBullet's. Without these corrections, every EAIK solution through PyBullet's FK produced large mismatches and every pose appeared unreachable. After applying both back-transforms to EAIK's IK inputs (and forward-transforms to its FK outputs), round-trip error drops below 0.001 mm / 0.001°. This is the kind of silent convention mismatch that makes analytical solvers harder to integrate than iterative ones — but the completeness benefit is worth the one-time cost.

**Quaternion ordering mismatch.** The assignment CSV format is (qw, qx, qy, qz) (scalar-first, standard in robotics literature), while PyBullet uses (qx, qy, qz, qw) (scalar-last). The csv_utils module applies explicit quat_wxyz_to_xyzw() conversions at every CSV read/write boundary.

**Manipulability at home configuration.** During development the sanity check tested manipulability at q = 0 and saw w = 0, which initially looked like a Jacobian bug. It isn't — UR5 at q = 0 is a genuine workspace-boundary singularity with the arm fully extended. The sanity check was corrected to evaluate manipulability at a bent pose (e.g., q = [0.5, −1.2, 1.5, −0.8, 1.57, 0.3]) where w ≈ 0.095 confirms the Jacobian is correct.

**IK accuracy note (PyBullet path).** PyBullet's calculateInverseKinematics accepts optional joint-limit / rest-pose arguments that activate a null-space solver. This variant trades Cartesian accuracy for joint-space proximity and produced 3–4 mm errors. Switching to the simple Jacobian IK with post-hoc limit checking brings position error below 0.1 mm.

## 6. Assumptions & Trade-offs

- **UR5** for 6-DOF spec conformance and ecosystem maturity.
- **PyBullet over Isaac Sim** for iteration speed in the 24-hour window. Trade-off accepted: no photorealistic rendering, simpler contact model — both irrelevant for kinematic validation.
- **EAIK for reachability, PyBullet for continuous paths.** EAIK's completeness directly benefits Objective 1's classification. For Objectives 2 and 3, continuity across a smooth path is the primary requirement, and warm-started iterative IK produces this naturally.
- **Default test trajectories** (circle for Obj 2, figure-8 for Obj 3) are generated when no input CSV is provided. The figure-8 was chosen for Obj 3 specifically because its crossover points create curvature peaks where time-scaling becomes visibly necessary.
- **10% safety margin** on joint velocity limits is a conservative default; could be exposed as a CLI flag for aggressive trajectories.

## 7. Future Improvements

(a) Use EAIK's all-branches output inside Objective 2's path-following to perform explicit branch continuity analysis (detecting when the optimal branch should change vs. being forced into one branch by warm-starting). (b) Replace numerical differentiation in Objective 3 with Ruckig or TOPP-RA to get smooth jerk-limited trajectories. (c) Add self-collision checking to Objective 1 so geometrically-infeasible arm configurations are also flagged.

---

**URDF source:** robot_descriptions.ur5_description → ur_description/urdf/ur5_robot.urdf
**Analytical IK:** EAIK (Ostermeier et al., 2025) — https://ostermd.github.io/EAIK
**Submission:** Robotics_Sim_Role_Apr2026 to company@cognitronai.digital
