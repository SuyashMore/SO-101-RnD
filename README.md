# Q-07

MuJoCo simulation of the [SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm: inverse kinematics,
interactive control and a gymnasium reach env.

```
so101/
  model/        SO-101 follower MJCF + meshes (TheRobotStudio/SO-ARM100 @ 5f6d2b8, Apache-2.0, unmodified)
                reach_scene.xml adds a floor and a red mocap target
  ik.py         TipSolver interface; damped least-squares IK for tip position (PositionIK) and pose (PoseIK)
  reach.py      SO101ReachEnv (gymnasium MujocoEnv), registered as SO101Reach-v0
  wrappers.py   TipActionWrapper: gripper tip pose (+ gripper opening) as the action, via a TipSolver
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

Action: 5 joint targets in [-1, 1] (gripper held at mid-range; `control_gripper=True` adds it as a 6th).
Obs (19, +1 gripper angle with `control_gripper`): joint angles and velocities, tip, target, tip->target.
Reward: -distance to target + bonus within 2 cm. Targets are sampled from collision-free random joint
configurations, so all are reachable. `info` has `self_collision` and `ground_collision` (bool).

### Tip pose as the action

```python
from so101.ik import PoseIK
from so101.wrappers import ActionRatePenalty, TipActionWrapper
base = gym.make("SO101Reach-v0", control_gripper=True)
env = TipActionWrapper(base)                         # x, y, z, gripper
# or TipActionWrapper(base, mode="delta")            # ... as moves of up to 2 cm per step
# or TipActionWrapper(base, solver=PoseIK)           # x, y, z, pitch, roll, gripper
env = ActionRatePenalty(env)                         # optional, outermost: penalise jitter in the policy's actions
obs, _ = env.reset()
obs, reward, terminated, truncated, info = env.step(env.to_action([0.25, 0.0, 0.15], pitch=1.0, gripper=0.5))
```

- x, y, z in [-1, 1]: a position in the workspace box (default x -0.35..0.48, y -0.45..0.45, z 0..0.55 m),
  or with `mode="delta"` a move of up to `max_move` m per step.
- pitch, roll (with `PoseIK`): pitch is the gripper's angle below horizontal (0 straight out, pi/2 down),
  roll is `wrist_roll`. Absolute over `pitch_range` / `roll_range` (default +-pi/2), or turns of up to `max_turn` rad.
- gripper open fraction in [0, 1] if the env has `control_gripper` (always absolute).
- `info` adds `ik_error` (m), `pitch_error` / `roll_error` (rad) and `reachable` (within 1 cm / 0.05 rad).
  The IK doesn't know about the floor, so a target below it is "reachable" and shows up as `ground_collision`.
- Obs appends the pose the last joint targets give (what `delta` moves from). `ActionRatePenalty` appends
  the previous action and subtracts `weight * |change in action|^2` (`info["action_rate"]`).

The solver is pluggable: `solver` is a factory called with the env's model (`PositionIK`, `PoseIK`,
`functools.partial(PoseIK, pitch_weight=...)`, or anything returning a `so101.ik.TipSolver`: `joints`,
`orientation`, `reset(q)`, `follow(target, q, rng)` returning joint targets and the pose they give).

The IK keeps a reachability map (which targets are reachable, with a joint configuration to start solving
from for each). It's built on first use (~1 s) and cached in `.cache/reach_maps/`, keyed by the arm's
geometry, so a changed model just builds a new one. Delete the folder to force a rebuild.
