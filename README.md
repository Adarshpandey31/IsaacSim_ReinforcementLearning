# Cobot Pick-and-Place with Reinforcement Learning

Learning a vertical top-down **pick-and-place / cube-lift** policy for a
**Universal Robots UR10e** arm fitted with a **Robotiq 2F-85** parallel gripper,
trained in **NVIDIA Isaac Sim** using the **Isaac Lab** reinforcement-learning
framework.

The agent is trained with **PPO** to reach above a cube, align over it, descend
vertically, close the gripper at the correct grasp pose, and lift — all from a
shaped, multi-stage reward signal. Training runs across many parallel simulated
environments on the GPU.

<p align="center">
  <em>Robot:</em> UR10e + Robotiq 2F-85 &nbsp;•&nbsp;
  <em>Sim:</em> Isaac Sim 4.5 / 5.0 / 5.1 &nbsp;•&nbsp;
  <em>RL:</em> Isaac Lab + RSL-RL (PPO)
</p>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
  - [Task & Scene](#task--scene)
  - [Observation Space](#observation-space)
  - [Action Space](#action-space)
  - [Reward Shaping](#reward-shaping)
  - [Terminations](#terminations)
  - [PPO Configuration](#ppo-configuration)
- [Registered Environments](#registered-environments)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Documentation](#documentation)
- [Optional: IDE & Omniverse Setup](#optional-ide--omniverse-setup)
- [Troubleshooting](#troubleshooting)
- [Acknowledgements](#acknowledgements)

---

## Overview

This repository is a self-contained Isaac Lab **project extension** (it lives
*outside* the core Isaac Lab tree and is installed in editable mode). All of the
task logic — robot configuration, scene, observations, actions, rewards, and
terminations — is defined in the `cobot` Python package under `source/cobot`.

The central challenge is teaching a 6-DoF industrial arm to perform a **reliable
top-down grasp**. Naïvely rewarding "gripper near the cube" produces side
swipes and premature closing. This project solves that with a **staged reward
curriculum** built around a *virtual Tool Center Point (TCP)* — a grasp-center
frame offset `0.18 m` from `wrist_3_link` — that mirrors how a scripted pick
motion would behave: hover → align → descend → grasp → lift.

## Key Features

- **Realistic robot model** — UR10e arm + Robotiq 2F-85 gripper loaded from
  Isaac Lab's asset library, grasping a `DexCube` on a lab table.
- **Manager-based RL environment** built on `ManagerBasedRLEnv`, with clean
  separation of scene / observations / actions / rewards / terminations / events.
- **Virtual TCP grasp model** — a `FrameTransformer` defines the true grasp
  center so rewards reason about *where the cube will actually be held*, not the
  wrist link.
- **Staged reward shaping** — hover, coarse + fine XY alignment, orientation
  shaping, vertical-descent progress, a high-weight vertical grasp-pose term,
  and explicit penalties that prevent side approaches and premature/too-high
  gripper closing.
- **Two control modes** — direct joint-position control and differential
  inverse-kinematics (IK) control of the end-effector.
- **PPO training** via [RSL-RL](https://github.com/leggedrobotics/rsl_rl)
  (primary), with an [rl_games](https://github.com/Denys88/rl_games) config also
  provided. Massively parallel GPU simulation (32+ environments).
- **Scripted baseline** — a deterministic state-machine pick-and-place
  controller (single- and multi-robot) that proves the task is physically
  solvable and serves as the reference behavior for reward design.
- **Developer tooling** — manual teleop with a full state recorder, a random
  dummy agent for action-space checks, gripper and grasp-offset diagnostics, a
  pickup-debug CSV logger, and environment listing.

> **New here? Read the [Project Guide](docs/PROJECT_GUIDE.md)** — a full
> walkthrough from Isaac Sim install → CUDA/driver setup → world creation →
> robot & physics → manual & scripted control → RL, plus every issue faced and
> how it was solved.

## How It Works

### Task & Scene

A UR10e + Robotiq 2F-85 stands at a lab table. A rigid `DexCube` (scaled to
80%) spawns on the table at a randomized position. A `UniformPoseCommand`
samples a target pose above the table that the policy is rewarded for moving the
cube toward. The scene is defined in
[`lift_env_cfg.py`](source/cobot/cobot/tasks/manager_based/cobot/lift_env_cfg.py)
and instantiated for the UR10e in
[`joint_pos_env_cfg.py`](source/cobot/cobot/tasks/manager_based/cobot/joint_pos_env_cfg.py).

- **Simulation:** `dt = 0.01 s`, `decimation = 2` (50 Hz control), episode
  length `10 s`, GPU PhysX.
- **Default parallel envs:** `32` for training, `50` for play.

### Observation Space

Both the policy and critic observe (concatenated):

| Term | Meaning |
| --- | --- |
| `joint_pos`, `joint_vel` | Arm joint positions / velocities (relative) |
| `object_position` | Cube position in the robot root frame |
| `target_object_position` | Commanded target pose |
| `ee_position` | End-effector / TCP position in root frame |
| `ee_to_object` | Vector from TCP to cube |
| `gripper_opening` | Robotiq finger opening |
| `gripper_midpoint_position` | Grasp-center (midpoint) position |
| `gripper_midpoint_to_object` | Vector from grasp center to cube |
| `actions` | Last action taken |

Observation corruption (noise) is enabled for the policy and disabled for the
critic (an asymmetric actor-critic setup).

### Action Space

- **Arm:** in the RL task, a **differential IK** action commands relative
  end-effector motion (`scale = (0.04, 0.04, 0.04, 0.01, 0.01, 0.01)` for
  XYZ + rotation), using a damped-least-squares solver. A joint-position
  control variant is also available.
- **Gripper:** a **binary** action — `open → finger_joint = 0.0`,
  `close → finger_joint = 0.72`.

### Reward Shaping

Defined in
[`mdp/rewards.py`](source/cobot/cobot/tasks/manager_based/cobot/mdp/rewards.py)
and weighted in `lift_env_cfg.py`. The terms form an implicit curriculum:

| Stage | Reward term | Weight | Purpose |
| --- | --- | ---: | --- |
| Approach | `hover_above_object` | +2 | Reach a hover point above the cube |
| Approach | `open_above_object` | +2 | Keep the gripper open while hovering |
| Align | `xy_align_object_coarse` / `_fine` | +4 / +4 | Center the TCP over the cube |
| Orient | `tcp_orientation` | +2 | Point the gripper straight down |
| Descend | `vertical_descent_progress` | +8 | Descend inside the column above the cube |
| Grasp | `vertical_grasp_pose` | +24 | Arrive at the precise grasp pose |
| Grasp | `close_action_at_grasp_pose` | +18 | Command *close* at the grasp pose |
| Grasp | `soft_close` / `close_at_grasp_pose` | +8 / +30 | Actually close on the cube |
| Penalty | `low_side_approach_penalty` | −6 | Discourage low side approaches |
| Penalty | `close_before_grasp_penalty` | −12 | Don't close before reaching the pose |
| Penalty | `close_too_high_penalty` | −12 | Don't close above grasp height |
| Smooth | `action_rate` | −1e-4 | Penalize jerky actions |

### Terminations

- `time_out` — episode exceeds `10 s`.
- `object_dropping` — cube falls below `-0.05 m` (knocked off the table).

### PPO Configuration

From
[`agents/rsl_rl_ppo_cfg.py`](source/cobot/cobot/tasks/manager_based/cobot/agents/rsl_rl_ppo_cfg.py):

- **Networks:** actor & critic MLPs `[256, 256, 128]`, ELU activation,
  observation normalization on.
- **Algorithm:** clip `0.2`, entropy coef `0.003`, `lr 3e-4` (adaptive,
  target KL `0.01`), `γ = 0.99`, `λ = 0.95`, 5 epochs × 4 minibatches.
- **Schedule:** `32` steps/env, **3000 iterations**, checkpoints every `100`.
- **Experiment name:** `cobot_pick_place` (logs land under `logs/rsl_rl/...`).

## Registered Environments

| Task ID | Control | RL config |
| --- | --- | --- |
| `Template-Cobot-v0` | Joint-position base env | — |
| `Template-Cobot-RL-v0` | Differential IK (relative) | RSL-RL PPO (`CobotLiftCubePPORunnerCfg`) |

> Tasks are registered with `gym.register(...)` in
> [`cobot/__init__.py`](source/cobot/cobot/tasks/manager_based/cobot/__init__.py).

## Project Structure

```text
IsaacSim_ReinforcementLearning/
├── source/cobot/                       # Installable Isaac Lab extension
│   ├── config/extension.toml           # Extension metadata & dependencies
│   ├── setup.py
│   └── cobot/
│       └── tasks/manager_based/cobot/
│           ├── __init__.py             # Gym task registration
│           ├── lift_env_cfg.py         # Scene, obs, actions, rewards, terminations
│           ├── joint_pos_env_cfg.py    # UR10e + Robotiq, joint-position control
│           ├── ik_rel_env_cfg.py       # Differential IK (relative) control
│           ├── ik_abs_env_cfg.py       # Differential IK (absolute) control
│           ├── cobot_env_cfg.py
│           ├── agents/                 # RSL-RL & rl_games PPO configs
│           └── mdp/                    # observations, rewards, terminations, ik
├── scripts/                            # Layout mirrors the IsaacLab repo
│   ├── environments/
│   │   ├── list_envs.py                # List/verify registered tasks
│   │   ├── random_agent.py             # Random/dummy agent (action-space sanity check)
│   │   ├── state_machine/
│   │   │   ├── zero_agent.py           # Scripted pick-and-place (single robot)
│   │   │   └── zero_agent_multi.py     # Scripted pick-and-place (vectorized multi-robot)
│   │   └── teleoperation/
│   │       └── manual.py               # Keyboard teleop + state/debug recorder
│   ├── tools/
│   │   ├── gripper.py                  # Isolated gripper grasp diagnostic
│   │   └── debug_grasp_offset.py       # Wrist vs virtual-TCP offset check
│   └── reinforcement_learning/
│       ├── rsl_rl/                     # train.py, play.py, cli_args.py,
│       │                               #   pickup_debug_logger.py (RSL-RL / PPO)
│       └── rl_games/                   # train.py, play.py (rl_games)
├── docs/PROJECT_GUIDE.md               # End-to-end project walkthrough
├── IsaacSim_Cornerstone_Report.pdf     # Project report
├── IsaacSim_Cornerstone_ppt.pdf        # Project slides
├── pyproject.toml                      # Ruff / pyright / pytest config
└── .vscode/                            # IDE setup helpers
```

## Installation

> **Prerequisites:** an NVIDIA RTX GPU and a working **Isaac Sim 4.5 / 5.0 / 5.1**
> + **Isaac Lab** installation. Python 3.10 or 3.11.

1. **Install Isaac Lab** by following the official
   [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
   The conda/uv route is recommended so `python` resolves to the Isaac Lab
   environment.

2. **Clone this repository** *outside* the `IsaacLab` directory:

   ```bash
   git clone https://github.com/Adarshpandey31/IsaacSim_ReinforcementLearning.git
   cd IsaacSim_ReinforcementLearning
   ```

3. **Install the `cobot` extension** in editable mode:

   ```bash
   # If Isaac Lab is in your active conda/uv env:
   python -m pip install -e source/cobot

   # Otherwise call Isaac Lab's launcher Python:
   # /PATH/TO/isaaclab.sh -p -m pip install -e source/cobot
   ```

> Throughout the commands below, replace `python` with
> `/PATH/TO/isaaclab.sh -p` (Linux) or `isaaclab.bat -p` (Windows) if Isaac Lab
> is **not** installed in your active Python environment.

## How to Run

### 1. List available tasks

```bash
python scripts/environments/list_envs.py
```

### 2. Sanity-check the environment

Run the random/dummy agent to confirm the scene and action spaces are wired
correctly, and print the offsets that fix the wrist-vs-TCP issue:

```bash
# Random-action agent (action-space sanity check)
python scripts/environments/random_agent.py --task=Template-Cobot-RL-v0

# Verify the virtual TCP offset (~[0, 0, 0.18] from wrist_3_link)
python scripts/tools/debug_grasp_offset.py --task=Template-Cobot-RL-v0 --num_envs=1
```

### 3. Run the scripted pick-and-place demo

`zero_agent.py` is the **deterministic state-machine controller** (not a
zero-action dummy) — it is the most reliable demonstration of the full
pick-and-place sequence. It runs on the absolute-IK task `Template-Cobot-v0`:

```bash
# Single robot (strongest, most reliable demo)
python scripts/environments/state_machine/zero_agent.py --task=Template-Cobot-v0 --num_envs=1

# Multi-robot vectorized demo (per-environment state machine)
python scripts/environments/state_machine/zero_agent_multi.py --task=Template-Cobot-v0 --num_envs=16
```

### 4. Train a policy

```bash
# Headless, many parallel envs (fastest):
python scripts/reinforcement_learning/rsl_rl/train.py --task=Template-Cobot-RL-v0 --headless

# Watch training in the viewer:
python scripts/reinforcement_learning/rsl_rl/train.py --task=Template-Cobot-RL-v0 --num_envs=32

# Record videos during training:
python scripts/reinforcement_learning/rsl_rl/train.py --task=Template-Cobot-RL-v0 --headless --video
```

Checkpoints and TensorBoard logs are written under
`logs/rsl_rl/cobot_pick_place/`.

### 5. Play / evaluate a trained policy

```bash
# Roll out the latest checkpoint
python scripts/reinforcement_learning/rsl_rl/play.py --task=Template-Cobot-RL-v0 --num_envs=50

# Single env with pickup-debug CSV logging (phase, XY/Z error, finger, action)
python scripts/reinforcement_learning/rsl_rl/play.py --task=Template-Cobot-RL-v0 --num_envs=1 \
    --checkpoint <checkpoint_path> --pickup_debug --max_steps=800
```

Loads the latest checkpoint (or `--checkpoint`) and rolls out the policy, also
exporting it to TorchScript (`policy.pt`) and ONNX (`policy.onnx`).

> An `rl_games` training/eval path is also available, e.g.
> `python scripts/reinforcement_learning/rl_games/train.py --task=Template-Cobot-RL-v0`.

### 6. Manual control & debugging

`scripts/environments/teleoperation/manual.py` provides keyboard joint/gripper teleoperation plus a full
state recorder (CSV/JSONL + waypoints) — useful for finding the correct grasp
offset and validating reward terms:

```bash
python scripts/environments/teleoperation/manual.py --task=Template-Cobot-RL-v0 --num_envs=1
```

## Documentation

- **[Project Guide](docs/PROJECT_GUIDE.md)** — full end-to-end walkthrough:
  Isaac Sim install, CUDA/driver selection, world creation, robot + physics,
  manual & scripted control, RL, and the complete issues-and-solutions log.
- **[IsaacSim_Cornerstone_Report.pdf](IsaacSim_Cornerstone_Report.pdf)** — formal project report.
- **[IsaacSim_Cornerstone_ppt.pdf](IsaacSim_Cornerstone_ppt.pdf)** — presentation slides.

## Optional: IDE & Omniverse Setup

<details>
<summary><strong>Set up the VS Code Python environment</strong></summary>

Press `Ctrl+Shift+P`, choose `Tasks: Run Task`, and run `setup_python_env`.
You'll be prompted for the absolute path to your Isaac Sim installation; this
generates `.vscode/.python.env` so Pylance can index Isaac Sim / Omniverse
modules.
</details>

<details>
<summary><strong>Load as an Omniverse extension</strong></summary>

An example UI extension lives in `source/cobot/cobot/ui_extension_example.py`.

1. Open **Window → Extensions**, then the **☰ menu → Settings**.
2. Under **Extension Search Paths**, add the absolute path to this repo's
   `source` directory (and to `IsaacLab/source` if not already present).
3. **☰ menu → Refresh**, find the extension under **Third Party**, and toggle
   it on.
</details>

## Troubleshooting

<details>
<summary><strong>Pylance is missing extension indexing</strong></summary>

Add the extension path to `.vscode/settings.json` under
`"python.analysis.extraPaths"`:

```json
{
    "python.analysis.extraPaths": ["<path-to-this-repo>/source/cobot"]
}
```
</details>

<details>
<summary><strong>Pylance crashes (out of memory)</strong></summary>

Too many indexed files. In `.vscode/settings.json`, comment out unused
Omniverse packages under `"python.analysis.extraPaths"`, e.g.
`omni.anim.*`, `omni.kit.*`, `omni.graph.*`, `omni.services.*`.
</details>

### Code formatting

This project uses [pre-commit](https://pre-commit.com/) (Ruff):

```bash
pip install pre-commit
pre-commit run --all-files
```

## Acknowledgements

Built on [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) and
[Isaac Lab](https://github.com/isaac-sim/IsaacLab), and scaffolded from the
official [Isaac Lab project/extension template](https://github.com/isaac-sim/IsaacLabExtensionTemplate).
Training uses [RSL-RL](https://github.com/leggedrobotics/rsl_rl) and
[rl_games](https://github.com/Denys88/rl_games).
