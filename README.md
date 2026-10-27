# Q-07

MuJoCo simulation of the [SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm: inverse kinematics,
interactive control and a gymnasium reach env.

```
so101/
  model/        SO-101 follower MJCF + meshes (TheRobotStudio/SO-ARM100 @ 5f6d2b8, Apache-2.0, unmodified)
                reach_scene.xml adds a floor and a red mocap target
  ik.py         damped least-squares position IK for the gripper tip
  reach.py      SO101ReachEnv (gymnasium MujocoEnv), registered as SO101Reach-v0
scripts/
  control.py    drive the arm in the MuJoCo viewer
```

## Setup

```
uv venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
```

## Control the arm

Run from the repo root. On macOS the IK modes need `mjpython` (installed with `mujoco`) instead of `python`.

```
.venv/bin/mjpython -m scripts.control               # drag the red ball, the gripper tip follows (IK)
.venv/bin/mjpython -m scripts.control --rectangle   # tip traces an upright rectangle in front of the arm
.venv/bin/python   -m scripts.control --sliders     # no IK: one slider per joint
```

- Move the ball: double-click it, then Ctrl+right-drag (Ctrl+Shift+right-drag for up/down).
- `wrist_roll` and `gripper` stay on their sliders in the Control panel (right); IK drives the other four joints.
- Rectangle options: `--center X Y Z` (m; x forward from the base, z height), `--size W H` (m), `--speed` (m/s).
- Bottom-left overlay: IK error (solution vs target) and tracking error (simulated arm vs target).

## Reach env

```python
import gymnasium as gym
import so101.reach  # registers SO101Reach-v0
env = gym.make("SO101Reach-v0")
# or without the import: gym.make("so101.reach:SO101Reach-v0")
```

Action: 5 joint targets in [-1, 1] (gripper held). Reward: -distance to target + bonus within 2 cm.
Targets are sampled from collision-free random joint configurations, so all are reachable.
