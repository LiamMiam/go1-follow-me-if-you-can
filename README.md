# Follow Me If You Can

**Learning human following for a quadruped robot (Unitree Go1) through terrain the robot cannot always cross, in Isaac Lab.**

A person walking through debris can climb a ledge, step over a fence or squeeze through a narrow gap. A legged robot following them often cannot. This project trains a Go1 in simulation to follow a person through cluttered 3D terrain and to decide, obstacle by obstacle, whether to reproduce the person's maneuver or to take a detour, using only onboard perception.

> Research project at the Matsuo-Iwasawa Lab, The University of Tokyo. Work in progress, simulation only (Isaac Lab 2.1). A paper is in preparation, so method details and results will be added after submission.

## Highlights

- **Hierarchical control:** a learned high-level follower sends velocity and body-height commands to a frozen low-level walking controller (also trained here), which lets the robot crouch under bars.
- **Measured robot limits:** an automated protocol measures what the Go1 can actually cross (step height, slope, clearance, corridor width).
- **Procedural scenarios:** a debris generator builds obstacle courses sized from those limits, with walls that block both motion and line of sight.
- **Realistic perception:** limited camera field of view, occlusion, noisy and delayed human keypoints, odometry drift.
- **Teacher-student training:** a privileged PPO teacher distilled into a recurrent, perception-only student.
- **Baselines:** path-replay and modular-planner followers that share the student's perception and controller.
- **Sim-to-sim check:** the walking policy is replayed in MuJoCo.

## Repository layout

```
source/IsaacLabGo1/IsaacLabGo1/tasks/manager_based/
├── go1_locomotion/        # low-level walking controller with body-height command
└── go1_follow_leader/     # human following: environments, debris scenarios, perception, rewards, policies, baselines
scripts/                   # training, distillation, evaluation, capability measurement, sanity checks
sim2sim_mujoco/            # sim-to-sim check of the walking policy in MuJoCo
```

Code comments are mostly in French.

## Installation

Tested on Windows 11 with Isaac Sim 4.5 / Isaac Lab 2.1, Python 3.10 and an NVIDIA RTX GPU.

1. Install Isaac Lab 2.1 by following the [official guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
2. Clone this repository outside the Isaac Lab directory and install the extension:
   ```bash
   git clone https://github.com/LiamMiam/go1-follow-me-if-you-can.git
   cd go1-follow-me-if-you-can
   python -m pip install -e source/IsaacLabGo1
   python scripts/list_envs.py   # lists the Go1-* tasks
   ```

No trained checkpoints are included. Training starts with the walking controller:

```bash
python scripts/rsl_rl/train.py --task Go1-Velocity-Rough-v0 --headless
```

## Built with

[Isaac Lab](https://github.com/isaac-sim/IsaacLab) (extension template), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), PyTorch, [MuJoCo](https://mujoco.org/). The Go1 MuJoCo model in `sim2sim_mujoco/go1_mujoco/` is from Unitree Robotics (BSD-3-Clause, license included).
