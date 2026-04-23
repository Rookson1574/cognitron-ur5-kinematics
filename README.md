# Cognitron Assignment — UR5 Kinematic Analysis

Three-objective pipeline for workspace analysis, path following, and
time-parameterized motion on a Universal Robots UR5 arm, using PyBullet
for kinematics and simulation.

---

## Directory Structure

```
cognitron_assignment/
├── src/
│   ├── common/
│   │   ├── robot.py            # UR5Robot: FK, seeded IK, Jacobian, manipulability
│   │   ├── csv_utils.py        # CSV I/O + quaternion convention helpers
│   │   └── visualization.py   # Plots (3-D scatter, joint trajectories, TCP vel) + VideoWriter
│   ├── objective1/
│   │   ├── reachability.py     # CLI: workspace reachability analysis
│   │   └── pose_sampler.py     # Random pose generator (uniform quaternion sampling)
│   ├── objective2/
│   │   ├── path_following.py   # CLI: warm-started IK path following
│   │   └── path_sampler.py     # Default circular path generator
│   └── objective3/
│       ├── time_parameterization.py  # CLI: time-parameterized motion (primary)
│       └── velocity_profiler.py      # Alternative: sinusoidal-speed circular path
├── data/
│   ├── input/                  # Generated or user-supplied input CSVs
│   └── output/                 # Pipeline output CSVs
├── plots/                      # PNG figures from each objective
├── videos/                     # MP4 recordings (originals + _2x speed variants)
├── docs/                       # Design documentation
├── sanity_check.py             # Verifies PyBullet + UR5 + FK/IK/Jacobian
├── requirements.txt
└── setup.sh
```

---

## Setup

```bash
git clone <repo-url>
cd cognitron_assignment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python sanity_check.py          # all checks should pass
```

The UR5 URDF is fetched automatically on first run by the
[`robot_descriptions`](https://github.com/robot-descriptions/robot_descriptions.py)
package (model: `ur5_description`).

---

## Objective 1 — Workspace Reachability

Classifies each pose in an input CSV as reachable or not via seeded IK +
FK round-trip verification (≤ 1 mm position error, ≤ 1° orientation error).

**Input CSV columns:** `Waypoint_idx, x, y, z, qw, qx, qy, qz`

```bash
# Use a user-supplied CSV
python -m src.objective1.reachability --input path/to/poses.csv

# Generate 100 random poses automatically (default)
python -m src.objective1.reachability

# Custom output directory, skip video
python -m src.objective1.reachability --input poses.csv --output-dir results/ --no-video
```

**Outputs**

| File | Description |
|------|-------------|
| `data/output/objective1_reachability.csv` | Input columns + `Reachable` + `Reason` |
| `plots/objective1_reachability.png` | 3-D scatter: green = reachable, red = unreachable |
| `videos/objective1_reachability.mp4` | Arm visiting each reachable pose |

**Reason codes:** `reachable` · `joint_limit_violation` · `no_ik_solution`

---

## Objective 2 — Continuous IK Path Following

Solves IK sequentially along a Cartesian path with warm-starting: each
solve is seeded from the previous joint solution, guaranteeing smooth
continuity. Computes Yoshikawa manipulability at every waypoint and falls
back to damped least-squares (DLS) if any joint jumps more than 20°.

**Input CSV columns:** `Waypoint_idx, x, y, z, qw, qx, qy, qz`

```bash
# User-supplied path
python -m src.objective2.path_following --input path/to/path.csv

# Default: 300-waypoint circle in the YZ plane (r = 15 cm, centre [0.5, 0, 0.4])
python -m src.objective2.path_following

# Custom output directory, skip video
python -m src.objective2.path_following --input path.csv --output-dir results/ --no-video
```

**Outputs**

| File | Description |
|------|-------------|
| `data/output/objective2_joint_trajectory.csv` | Pose + `q1..q6` + `manipulability` + `is_singular` |
| `plots/objective2_joint_positions.png` | Joint angle vs waypoint index |
| `plots/objective2_manipulability.png` | Yoshikawa index along path |
| `videos/objective2_path_following.mp4` | Smooth continuous arm motion |

**Default path results:** 0 joint jumps · 0 DLS fallbacks · 0 singular waypoints ·
manipulability range [0.076, 0.085].

---

## Objective 3 — Time-Parameterized Motion

Assigns real timestamps to a joint trajectory based on a per-waypoint target
TCP speed. Where joint velocity limits would be exceeded, each segment's
time step is scaled locally so no joint exceeds 90 % of its limit. The TCP
velocity plot visibly dips below the requested speed at high-curvature
segments — demonstrating that joint dynamics, not just geometry, constrain
Cartesian performance.

**Input CSV columns:** `Waypoint_idx, x, y, z, qw, qx, qy, qz, target_speed_mm_s`

```bash
# User-supplied path + speed profile
python -m src.objective3.time_parameterization --input path/to/path_with_speed.csv

# Default: 300-waypoint figure-8 at 1000–1800 mm/s (triggers joint limit scaling)
python -m src.objective3.time_parameterization

# Custom output directory, skip video
python -m src.objective3.time_parameterization --input path.csv --output-dir results/ --no-video
```

**Outputs**

| File | Description |
|------|-------------|
| `data/output/objective3_time_parameterized.csv` | Pose + speed + `timestamp_s` + `q1..q6` + `q1_dot..q6_dot` + `q1_ddot..q6_ddot` + `tcp_speed_mm_s` |
| `plots/objective3_joint_positions.png` | Joint angle vs time |
| `plots/objective3_joint_velocities.png` | Joint velocity vs time (red = limit) |
| `plots/objective3_joint_accelerations.png` | Joint acceleration vs time |
| `plots/objective3_tcp_velocity.png` | Actual vs target TCP speed |
| `videos/objective3_time_parameterized.mp4` | Time-parameterized arm motion |

**Default path results:** global time-scale factor s = 1.213 ·
fastest feasible traversal = 0.604 s · TCP speed dips 316 mm/s below
target at figure-8 crossover points.

---

## Videos

Each objective has an original recording and a 2× playback version:

```
videos/
  objective1_reachability.mp4          (22 MB, 1×)
  objective1_reachability_2x.mp4       (20 MB, 2×)
  objective2_path_following.mp4        ( 4.5 MB, 1×)
  objective2_path_following_2x.mp4     ( 4.2 MB, 2×)
  objective3_time_parameterized.mp4    ( 4.5 MB, 1×)
  objective3_time_parameterized_2x.mp4 ( 4.1 MB, 2×)
```

---

## Robot Model

The UR5 URDF is loaded via:

```python
from robot_descriptions.loaders.pybullet import load_robot_description
load_robot_description("ur5_description")
```

**Source:** [`robot_descriptions`](https://github.com/robot-descriptions/robot_descriptions.py)
package, `ur5_description` model — Universal Robots UR5 (6-DOF serial manipulator,
850 mm reach, ±360° joint range except elbow ±180°, max joint velocity 3.15–3.20 rad/s).

---

## Implementation Notes

### IK accuracy
PyBullet's null-space IK variant (called with `lowerLimits/upperLimits/restPoses`)
uses a secondary objective that trades Cartesian accuracy for joint-space proximity,
causing 3–4 mm position errors. All three objectives use the simple Jacobian IK
(seeded via `set_joints()`, limits validated post-hoc) which achieves < 0.1 mm.

### Quaternion convention
Input CSVs use **(qw, qx, qy, qz)** order. PyBullet uses **(qx, qy, qz, qw)**.
All conversion is handled by `csv_quat_to_pybullet()` / `pybullet_quat_to_csv()`
in `src/common/csv_utils.py`.

### Warm-starting
`UR5Robot.ik(seed=q_prev)` calls `set_joints(q_prev)` before each
`calculateInverseKinematics` call. Because PyBullet's IK starts from the
current robot state, this is sufficient to maintain solution continuity
without any additional bookkeeping.
