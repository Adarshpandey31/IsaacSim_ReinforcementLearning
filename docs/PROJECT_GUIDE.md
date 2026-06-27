# Project Guide — UR10e Pick-and-Place in Isaac Sim / Isaac Lab

This guide walks through the project end to end, in the same order the work was
actually built up: from installing the simulator, to creating the world, adding
the robot and physics, controlling it by hand and with a scripted state machine,
and finally training a reinforcement-learning policy. The last section
documents every major issue encountered and how it was solved.

It is the practical companion to the formal write-up in
[`IsaacSim_Cornerstone_Report.pdf`](../IsaacSim_Cornerstone_Report.pdf) and the
slides in [`IsaacSim_Cornerstone_ppt.pdf`](../IsaacSim_Cornerstone_ppt.pdf).

**Authors:** Adarsh Pandey (2025JRB2021), Pritosh Kumar (2025JRB2025) ·
**Guide:** Prof. Sunil Jha · IIT Delhi, M.Tech Robotics Cornerstone Project.

---

## Contents

1. [Development Platform](#1-development-platform)
2. [Isaac Sim Installation](#2-isaac-sim-installation)
3. [CUDA and GPU Driver Selection](#3-cuda-and-gpu-driver-selection)
4. [Isaac Lab Installation & This Project](#4-isaac-lab-installation--this-project)
5. [World Creation (the Scene)](#5-world-creation-the-scene)
6. [Adding the Robot (UR10e + Robotiq 2F-85)](#6-adding-the-robot-ur10e--robotiq-2f-85)
7. [Adding the Ground Plane and Physics](#7-adding-the-ground-plane-and-physics)
8. [Manual Control and Diagnostics](#8-manual-control-and-diagnostics)
9. [Scripted Pick-and-Place](#9-scripted-pick-and-place)
10. [Reinforcement Learning with PPO](#10-reinforcement-learning-with-ppo)
11. [Reward Design Evolution](#11-reward-design-evolution)
12. [Issues Faced and Solutions](#12-issues-faced-and-solutions)
13. [Results and Honest Status](#13-results-and-honest-status)
14. [Future Work](#14-future-work)

---

## 1. Development Platform

The project was developed and validated on the following stack:

| Component | Detail |
| --- | --- |
| Operating system | Ubuntu 22.04 LTS |
| GPU | NVIDIA GeForce RTX 4060 (CUDA-capable workstation) |
| Simulation stack | Isaac Sim + Isaac Lab (manager-based workflow) |
| Python environment | Conda environment for Isaac Lab |
| Robot | Universal Robots UR10e |
| Gripper | Robotiq 2F-85 |
| Learning pipeline | RSL-RL PPO (rl_games scripts kept for comparison) |
| Tooling | Python, PyTorch, VS Code, Linux terminal |

> Isaac Sim is the **physics/rendering simulator**; Isaac Lab is the
> **robot-learning framework** layered on top of it. Isaac Sim gives the
> physical tabletop world; Isaac Lab turns that world into a trainable RL task.

---

## 2. Isaac Sim Installation

Isaac Sim provides the USD scene, collision geometry, joint actuation,
rigid-body physics, contact behavior, lighting, and rendering. It must be
installed before Isaac Lab.

**Recommended: pip / conda install (Isaac Sim 4.5+).**

```bash
# 1. Create an isolated Python environment (Python 3.10 or 3.11)
conda create -n isaaclab python=3.10
conda activate isaaclab

# 2. Install a CUDA-enabled PyTorch build (see Section 3 for CUDA selection)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. Install Isaac Sim into the same environment
pip install --upgrade pip
pip install isaacsim[all,extscache]==4.5.0 --extra-index-url https://pypi.nvidia.com
```

**Alternative: the Omniverse binary / container install.** If you use the
standalone Isaac Sim binary instead of the pip package, you launch Python
through Isaac Sim's own interpreter (`isaaclab.sh -p` / `isaaclab.bat -p`)
rather than the conda `python`. Both routes work for this project; the conda
route is simpler because `python scripts/...` "just works".

**Verify Isaac Sim launches** before continuing:

```bash
# pip install:
isaacsim
# binary install:
./isaac-sim.sh
```

A window should open with an empty stage. If it does, the simulator and the GPU
driver are talking to each other correctly.

---

## 3. CUDA and GPU Driver Selection

Isaac Sim runs on the GPU through CUDA, so the **driver**, the **CUDA runtime
that PyTorch ships with**, and the **GPU** must all be compatible. This was one
of the first things validated on the RTX 4060 workstation.

**Step 1 — Install/verify the NVIDIA driver.**

```bash
# Check current driver + the maximum CUDA version it supports (top-right of the table)
nvidia-smi

# If no driver (or an old one), install a recent stable driver, e.g.:
sudo ubuntu-drivers autoinstall      # picks a recommended driver
# or pin a specific one:
sudo apt install nvidia-driver-550
sudo reboot
```

After reboot, `nvidia-smi` should list the RTX 4060 and a **Driver Version** and
**CUDA Version** (e.g. `CUDA Version: 12.4`). That CUDA number is the *highest*
runtime the driver supports.

**Step 2 — Match PyTorch's CUDA build to the driver.**

You do **not** need a separate system-wide CUDA toolkit — the `pip` PyTorch
wheels bundle their own CUDA runtime. You only need a driver new enough for the
chosen wheel:

| PyTorch wheel | Needs driver supporting |
| --- | --- |
| `cu118` (CUDA 11.8) | older drivers, very compatible |
| `cu121` (CUDA 12.1) | driver CUDA ≥ 12.1 |
| `cu124` (CUDA 12.4) | driver CUDA ≥ 12.4 |

Pick the highest your driver supports. On the RTX 4060 (Ada / `sm_89`), a
CUDA 12.x build is recommended.

**Step 3 — Confirm PyTorch sees the GPU.**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Expected: 2.x.x+cu121 True NVIDIA GeForce RTX 4060
```

If this prints `False`, the driver/CUDA/PyTorch versions are mismatched — fix
that *before* touching any simulation code, because every script below depends
on a working CUDA device.

---

## 4. Isaac Lab Installation & This Project

With Isaac Sim working, install Isaac Lab and this project's `cobot` extension.

```bash
# 1. Clone and install Isaac Lab (follow the official guide for your version)
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab && ./isaaclab.sh --install   # or: ./isaaclab.sh -i

# 2. Clone THIS project OUTSIDE the IsaacLab directory
cd ..
git clone https://github.com/Adarshpandey31/IsaacSim_ReinforcementLearning.git
cd IsaacSim_ReinforcementLearning

# 3. Install the cobot extension in editable mode
python -m pip install -e source/cobot
```

**Validate the install** by listing the registered tasks — this is the single
most useful "is everything wired up?" check:

```bash
python scripts/environments/list_envs.py --keyword Cobot
```

You should see the two registered environments:

- **`Template-Cobot-v0`** — absolute-IK environment used for **manual and
  scripted** control.
- **`Template-Cobot-RL-v0`** — relative-IK environment used for **RL/PPO**.

If the tasks do not appear, the extension is not installed or `import
cobot.tasks` is failing — re-run step 3 and check the console for import errors.

---

## 5. World Creation (the Scene)

The world is a table-top manipulation scene, defined declaratively as an Isaac
Lab `InteractiveSceneCfg` in
[`lift_env_cfg.py`](../source/cobot/cobot/tasks/manager_based/cobot/lift_env_cfg.py).
Rather than placing prims by hand in the GUI, the scene is built from code so it
can be vectorized into many parallel copies.

| Element | Role |
| --- | --- |
| **Table** (`SeattleLabTable`) | The manipulation surface (`pos=[0.5, 0, 0]`). |
| **Ground plane** | Stable world reference under the table. |
| **Dome light** | Scene illumination for rendering and inspection. |
| **Cube** (`DexCube`) | The rigid object to be picked and placed. |
| **UR10e + Robotiq** | The manipulator and end-effector. |
| **Frame transformer** | Defines the virtual TCP / grasp-center frame. |

Key timing/scene parameters (set in `LiftEnvCfg.__post_init__`):

```python
scene = ObjectTableSceneCfg(num_envs=32, env_spacing=2.5)
decimation       = 2        # RL acts every 2 physics steps -> 50 Hz control
episode_length_s = 10.0
sim.dt           = 0.01     # 100 Hz physics
render_interval  = decimation
```

`num_envs` can be overridden from the command line for a quick sanity check, a
single-robot visualization, or a long parallel training run.

---

## 6. Adding the Robot (UR10e + Robotiq 2F-85)

The robot is imported from Isaac Lab's asset library
(`UR10e_ROBOTIQ_2F_85_CFG`) and customized in
[`joint_pos_env_cfg.py`](../source/cobot/cobot/tasks/manager_based/cobot/joint_pos_env_cfg.py).
The task uses **six arm joints** and **one driving finger joint**.

| Arm joints | Gripper joint |
| --- | --- |
| `shoulder_pan_joint` | `finger_joint` |
| `shoulder_lift_joint` | |
| `elbow_joint` | |
| `wrist_1_joint` | |
| `wrist_2_joint` | |
| `wrist_3_joint` | |

**Home pose.** The arm is started pre-folded over the table so IK and learning
begin in a reachable, non-singular configuration (a zero pose would extend the
arm horizontally and cannot descend onto a cube at `z ≈ 0.05 m`):

```python
UR10E_TASK_CFG.init_state.joint_pos = {
    "shoulder_pan_joint":  0.0,
    "shoulder_lift_joint": -1.20,
    "elbow_joint":          1.40,
    "wrist_1_joint":       -1.60,
    "wrist_2_joint":       -1.57,
    "wrist_3_joint":        0.0,
    "finger_joint":         0.03,   # slightly open
}
```

### The Wrist-Frame vs TCP-Frame problem (the key insight)

The most important technical discovery of the project: **`wrist_3_link` is not
the grasp point.** Early on, rewards and IK aligned the *wrist* with the cube.
Visually the robot looked correct, but the gripper jaws were offset by ~18 cm,
so the cube was never centered between the fingers and grasps failed.

The fix is a **virtual TCP / grasp-center frame**, defined once and reused
everywhere (the same offset appears in the `ee_frame`, the relative-IK action,
and the absolute-IK action):

```python
GRASP_CENTER_OFFSET = [0.0, 0.0, 0.18]   # from wrist_3_link, in meters

self.scene.ee_frame = FrameTransformerCfg(
    prim_path="{ENV_REGEX_NS}/Robot/base_link",
    target_frames=[
        FrameTransformerCfg.FrameCfg(
            prim_path="{ENV_REGEX_NS}/Robot/wrist_3_link",
            name="end_effector",
            offset=OffsetCfg(pos=GRASP_CENTER_OFFSET),
        ),
    ],
)
```

Because rewards, observations, and actions all reference this single frame, they
finally agree on *where the cube will actually be held*. You can verify the
offset at runtime with:

```bash
python scripts/tools/debug_grasp_offset.py --task Template-Cobot-RL-v0 --num_envs 1
# Prints wrist pose, virtual TCP pose, and the local offset (~[0, 0, 0.18]).
```

### Control modes

- **Joint-position control** — basic debugging, confirming joint directions.
- **Differential IK (relative)** — used by the RL policy; commands relative
  end-effector motion (`ik_rel_env_cfg.py`).
- **Differential IK (absolute)** — used by scripted control; commands absolute
  TCP poses (`ik_abs_env_cfg.py`, exposed as `Template-Cobot-v0`).

---

## 7. Adding the Ground Plane and Physics

Manipulation is **physics-driven**: the cube is not auto-attached to the
gripper. It must be physically trapped between the jaws, so contact and solver
settings matter.

**Ground plane and lighting** anchor the world:

```python
plane = AssetBaseCfg(prim_path="/World/GroundPlane",
                     init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, -1.05]),
                     spawn=GroundPlaneCfg())
light = AssetBaseCfg(prim_path="/World/light",
                     spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0))
```

**Cube physics** are tuned for stable grasping (more solver iterations, bounded
depenetration velocity, gravity enabled):

```python
self.scene.object = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Object",
    init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0.0, 0.055], rot=[1, 0, 0, 0]),
    spawn=UsdFileCfg(
        usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
        scale=(0.8, 0.8, 0.8),
        rigid_props=RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        ),
    ),
)
```

**Global PhysX settings** (in `LiftEnvCfg.__post_init__`) reduce contact
jitter and size the GPU contact buffers:

```python
self.sim.physx.bounce_threshold_velocity = 0.01
self.sim.physx.friction_correlation_distance = 0.00625
self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
```

> The cube prim path is `.../Object` (not `.../Cube`). Diagnostic scripts that
> read the cube directly from the USD stage must use this exact path.

---

## 8. Manual Control and Diagnostics

Before any autonomy, the environment was validated by hand. Manual control
confirmed that the robot appears correctly, actions reach the expected joints,
the gripper opens/closes, the cube exists as a rigid body, and the body/joint
names are correct.

```bash
python scripts/environments/teleoperation/manual.py --task Template-Cobot-RL-v0 --num_envs 1
```

| Function | Keys |
| --- | --- |
| Select joint | `1`–`6` arm joints, `7` finger joint |
| Move selected joint | `j` decrease, `k` increase |
| Gripper | `o` open, `c` close to test value |
| Debug | `p` print snapshot, `s` save waypoint JSON, `l` toggle logging |
| Reset / quit | `r` reset, `q` quit |

**Key outcome:** visual closeness to the cube is *not* sufficient. The gripper
body origins are not reliable fingertip contact points, and the wrist frame is
not the grasp center — which is exactly what motivated the virtual TCP frame in
Section 6.

Two more focused diagnostics:

```bash
# Isolated gripper test: descend in tiny steps, close only, hold, tiny lift
python scripts/tools/gripper.py --task Template-Cobot-v0 --num_envs 1

# Print wrist vs TCP vs finger-body offsets
python scripts/tools/debug_grasp_offset.py --task Template-Cobot-RL-v0 --num_envs 1
```

---

## 9. Scripted Pick-and-Place

A **deterministic state machine** was built before RL. It serves two purposes:
it is the most reliable demonstration output, and it proves the task is
*physically solvable* — if a scripted controller cannot pick the cube, RL will
not magically fix a bad TCP frame or gripper mapping.

```bash
# Single robot — the strongest, most reliable demo
python scripts/environments/state_machine/zero_agent.py --task Template-Cobot-v0 --num_envs 1

# Multi-robot vectorized demo (per-environment state machine)
python scripts/environments/state_machine/zero_agent_multi.py --task Template-Cobot-v0 --num_envs 16
```

> Note: `zero_agent.py` is **not** a zero-action dummy — it is the scripted
> pick-and-place controller. (`scripts/environments/random_agent.py` is the actual
> random/dummy agent used only to sanity-check the action space.)

**Phase flow:**

```
REST → APPROACH_ABOVE_PICK → APPROACH_PICK → SETTLE_AT_PICK → GRASP
     → LIFT → MOVE_ABOVE_PLACE → LOWER_TO_PLACE → RELEASE → RETRACT → DONE
```

Two ideas make it robust:

1. **Delta-motion (small Cartesian steps).** Jumping straight to the cube pose
   pushes the cube or causes unstable IK. The controller instead clamps each
   step (e.g. `max_step_xy ≈ 0.008`, `max_step_z ≈ 0.006`) and keeps correcting
   XY while descending, so the TCP stays centered above the cube.
2. **Fixed downward orientation.** A constant top-down quaternion
   (`[w,x,y,z] = [0,1,0,0]`) keeps the jaws vertical, so even with correct
   position the gripper never contacts the cube at a tilt.

The single-env controller also includes a **lift-verify + automatic regrasp**:
if the cube does not rise after closing, it lowers the grasp offset and retries.

---

## 10. Reinforcement Learning with PPO

The pick task is expressed as a `ManagerBasedRLEnv` and trained with **PPO via
RSL-RL**. The RL environment (`Template-Cobot-RL-v0`) uses relative differential
IK so the policy commands small end-effector deltas.

**Action space (7-D):**

| Term | Dim | Meaning |
| --- | --- | --- |
| `arm_action` | 6 | Relative IK pose command for the UR10e |
| `gripper_action` | 1 | Binary open/close mapped to `finger_joint` |

**Observation space** (policy and critic): joint positions/velocities, cube
position in the root frame, commanded target pose, previous action, TCP
position, TCP→cube vector, gripper opening, and gripper-midpoint geometry.

**PPO configuration** (`agents/rsl_rl_ppo_cfg.py`):

| Parameter | Value |
| --- | --- |
| `num_steps_per_env` | 32 |
| `max_iterations` | 3000 |
| `save_interval` | 100 |
| Actor / critic hidden dims | `[256, 256, 128]` (ELU) |
| clip / γ / λ | 0.2 / 0.99 / 0.95 |
| Learning rate | `3e-4` (adaptive, target KL 0.01) |
| Epochs / mini-batches | 5 / 4 |
| Experiment name | `cobot_pick_place` |

**Training and playback:**

```bash
# Quick sanity run (few envs, few iterations)
python scripts/reinforcement_learning/rsl_rl/train.py --task Template-Cobot-RL-v0 \
    --num_envs 8 --max_iterations 10 --headless --run_name sanity

# Longer training run
python scripts/reinforcement_learning/rsl_rl/train.py --task Template-Cobot-RL-v0 \
    --num_envs 256 --max_iterations 500 --headless --run_name pickup_v1

# Playback with pickup-debug CSV logging
python scripts/reinforcement_learning/rsl_rl/play.py --task Template-Cobot-RL-v0 \
    --num_envs 1 --checkpoint <checkpoint_path> --pickup_debug --max_steps 800
```

Logs and checkpoints land under `logs/rsl_rl/cobot_pick_place/`. `play.py` also
exports the trained policy to TorchScript (`policy.pt`) and ONNX
(`policy.onnx`).

---

## 11. Reward Design Evolution

The reward function went through several iterations — this history is one of the
most instructive parts of the project.

1. **Sparse rewards failed.** The first setup (reach, lift, hold, etc.) left
   almost every term at zero and a mean reward near `0.01`: the policy rarely
   experienced any success signal.
2. **Coarse-to-fine shaping.** Adding a coarse reaching term (large `std`) gave
   a useful gradient when far away, while a fine term (small `std`) rewarded
   precise alignment near the grasp. Mean reward rose to ~4–8.
3. **Scripted-style vertical philosophy.** The reward was redesigned to follow
   the *same physical sequence* as the scripted controller: hover → keep gripper
   open → align XY → maintain orientation → descend vertically → reach grasp
   height → close only at the grasp pose → lift and hold. A stable shaped run
   reached ~115–121 mean reward.

The final reward set (in
[`mdp/rewards.py`](../source/cobot/cobot/tasks/manager_based/cobot/mdp/rewards.py))
adds explicit **penalties** that proved essential:

- low **side-approach** penalty (don't come in from the side),
- **close-before-grasp** penalty (don't close early),
- **close-too-high** penalty (don't close above grasp height),
- **action-rate** smoothing.

A separate instability is documented in Section 12: a joint-velocity penalty
that destabilized training and was removed.

---

## 12. Issues Faced and Solutions

The complete catalogue of problems encountered during the project, from the
report and slides:

| Problem | Observed effect | Solution / learning |
| --- | --- | --- |
| **Isaac Sim / Isaac Lab install complexity** | Examples/scripts failed until the env was sourced correctly | Validated setup via env listing; isolated path issues before debugging code |
| **CUDA / driver / PyTorch mismatch** | GPU not available or sim crashes | Matched NVIDIA driver ↔ PyTorch CUDA wheel; confirmed `torch.cuda.is_available()` first |
| **Custom task not visible** | Training command couldn't find the env | Registered `Template-Cobot-v0` and `Template-Cobot-RL-v0` via `gym.register` |
| **Wrong training script path** | Python couldn't open the expected path | Used the real path `scripts/reinforcement_learning/rsl_rl/train.py` |
| **Action-dimension mismatch** | Scripts crashed assuming the wrong action length | Inspected `action_manager.active_terms`/dims at runtime; handled `[7]` and `[7,1]` layouts |
| **No gripper action** | Arm moved but could not grasp | Added a binary gripper action on `finger_joint` |
| **Wrist aligned instead of TCP** | Robot looked near the cube but missed the grasp | Added a virtual TCP via `FrameTransformerCfg` + the same IK `body_offset` |
| **Finger body origins misleading** | Finger origins sat near the wrist, not the contact point | Used the virtual TCP/grasp center instead of raw finger bodies |
| **Side approach pushed the cube** | Cube moved before grasp | Hover-above, then vertical descent with small delta steps |
| **Jerky IK motion** | Large target jumps → unstable motion | Limited Cartesian step size and smoothed joint targets |
| **Gripper closing too high** | Gripper closed above the cube and missed | Added close-height penalties and revised grasp-height logic (0.070 m, not 0.035 m) |
| **Sparse lift reward** | PPO never discovered lifting | Added shaping for hover, XY align, descent, and close-at-grasp |
| **Joint-velocity penalty explosion** | Value loss went infinite, reward extremely negative | Removed/heavily clipped the unstable `joint_vel_l2` penalty |
| **PPO config-key mismatch** | PPO received unsupported config keys | Filtered config keys against the installed RSL-RL `PPO.__init__` signature (see `play.py`) |
| **Hydra / argparse conflicts** | Arguments unrecognized or duplicated | Reworked parsing; preserved Hydra overrides via `parse_known_args` |
| **Visual debugging insufficient** | Robot looked close but behavior still failed | Added a CSV logger (phase, XY/Z error, finger state, orientation, actions) |

A representative debug line that captured the remaining RL challenge:

```text
[PICKUP-DEBUG] step=0275 phase=AT_GRASP_OPEN xy=0.004 z_tcp-cube=0.030 \
  grasp_z_err=-0.005 finger=0.000 ori_err=0.444 close_high=0
```

The TCP was aligned in XY, near grasp height, and acceptably oriented — but the
**gripper stayed open**. RL had learned the approach but not the precise timing
of the close-and-lift.

---

## 13. Results and Honest Status

| Area | Status |
| --- | --- |
| Environment setup | **Working** — robot, cube, table, lighting, physics, actions, observations, rewards, terminations all defined |
| Manual control | **Working** — used for joint, gripper, cube, and body-frame debugging |
| Scripted single-robot demo | **Strongest result** — reliable vertical approach + pick-and-place |
| Scripted multi-robot demo | **Partial** — some robots pick; robust behavior needs per-env condition-based transitions |
| RL training pipeline | **Working** — PPO training, checkpointing, playback, debug logging all functional |
| RL policy behavior | **Partial** — learned approach, XY alignment, improved descent; not yet reliable close-and-lift |

**Honest final statement.** The scripted pipeline is functional and proves the
environment is physically solvable. The RL environment and PPO pipeline are
functional, and the policy reached the key milestone of bringing the TCP to the
cube center with an improved vertical approach. The remaining RL challenge is
reliable **close-and-lift** coordination — a function of grasp-height gating,
gripper-command mapping, contact physics, and reward sequencing.

---

## 14. Future Work

- Finalize the close-at-grasp reward by matching the grasp-height target to the
  true visual TCP/cube geometry.
- Verify the gripper command sign and open/close thresholds across scripted and
  RL modes.
- Add lift rewards only **after** reliable gripper closure is observed.
- Extend from pick-up to full pick-**and-place** with place-goal tracking.
- Implement per-environment state machines for robust multi-robot scripted demos.
- Add camera-based perception so the cube pose is *estimated*, not read from sim.
- Apply domain randomization (cube pose, friction, mass, lighting, contact).
- Prepare sim-to-real: match UR10e joint limits, TCP calibration, gripper
  interface, and ROS 2 hardware control.
```

