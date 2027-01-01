# SO-101 RnD

Experiments with the [SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm: a MuJoCo simulation
(inverse kinematics, gymnasium envs, PPO) and real leader/follower arms running a learned imitation policy.

**[Blog: progress so far](https://suyashmore.github.io/SO-101-RnD/)**

| Learned policy on the real arm | Scripted pick and toss in sim |
|---|---|
| ![ACT policy pushing a cube into a taped square](docs/media/act_success_1.gif) | ![Simulated arm tossing a cube](docs/media/sim_toss.gif) |

## Status

- **Sim:** reach, pick and toss work; PPO solves reaching and grasp-and-lift.
- **Real arms:** calibrated, teleoperation and recording working.
- **Imitation:** an ACT policy trained on 82 demos pushes a cube into a square from some start positions.
  Informally 11 of 20 runs; no controlled measurement yet.
- **Known problems:** see [What went wrong so far](https://suyashmore.github.io/SO-101-RnD/posts/what-went-wrong.html).

## How the imitation policy runs

```mermaid
flowchart LR
  A[Teleoperation] --> B[82 demo episodes] --> C[ACT training<br/>GPU PC] --> D[Policy on the Mac] --> E[Low-pass filter] --> F[Follower arm]
  F -- camera --> D
```

## Layout

```
so101/
  model/        SO-101 follower MJCF + meshes (TheRobotStudio/SO-ARM100 @ 5f6d2b8, Apache-2.0, unmodified)
                reach_scene.xml adds a floor, a red mocap target and a blue 3 cm cube (free body)
  env.py        load_model (adds gripper pads, see below) and SO101Env, the envs' shared base
  ik.py         TipSolver interface; damped least-squares IK for tip position (PositionIK) and pose (PoseIK)
  reach.py      SO101ReachEnv, registered as SO101Reach-v0
  pick.py       SO101PickEnv: move the cube to a goal, registered as SO101Pick-v0
  goals/        the goals (tasks) for it, each with rewards to compare: see so101/goals/README.md
  wrappers.py   TipActionWrapper: gripper tip pose (+ gripper opening) as the action, via a TipSolver
  rl.py         RL tasks (env + action space), env factories, evaluate(), the eval callback
  mjx/          the same tasks in MJX (JAX), for training on a GPU: see "MJX" below
    model.py    the scene with collision geometry MJX can simulate fast
    ik.py       the tip IK in JAX
    goals.py    the goals and rewards as JAX functions, twins of so101/goals
    env.py      the tasks as pure reset / step functions (jit, vmap)
    ppo.py      PPO in JAX, over all of JAX's devices; MJXPolicy runs a trained policy in the CPU envs
scripts/
  control.py    drive the arm in the MuJoCo viewer
  scripted_pick.py  hand-written pick through the RL action space: checks SO101Pick-v0 is solvable
  scripted_toss.py  the same pick, then throws the cube straight up
  train.py      train a PPO policy (Stable-Baselines3), with evals and checkpoints, into runs/
  train_mjx.py  the same in MJX: thousands of envs at once, on a GPU if there is one
  evaluate.py   score a trained policy (either kind), or the scripted pick, on fixed seeds; --render to watch it
  check_mjx.py  check the MJX port against the CPU sim
  real/         the real arms: pose checks, sim mirroring, smoothed policy rollout (see REAL.md)
calibration/    backup of the real arms' calibration
docs/           the blog (GitHub Pages)
```

## Setup

```
uv venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
```

The same on macOS and Linux: on Linux it installs JAX's CUDA build, which uses an NVIDIA GPU when there
is one (driver only; CUDA itself comes with the wheels) and the CPU otherwise.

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

## Pick env

```python
import so101.pick  # registers SO101Pick-v0
env = TipActionWrapper(gym.make("SO101Pick-v0"), solver=PoseIK, mode="delta", max_move=0.01)
```

The cube starts flat at any yaw, 0.18-0.30 m from the base and up to 45 deg to either side (where the
gripper can point straight down at it). The goal (red ball) is placed independently over the same area,
5-15 cm up (`cube_dist`, `cube_angle`, `goal_height`).
Action: SO101Reach-v0's with `control_gripper`, so the tip-pose wrapper above works on it; with these
settings x, y, z, pitch, roll deltas and the gripper's open fraction.
Obs (38; `so101.pick.OBS` has the slices by name): arm + gripper angles and velocities, grasp point (between
the jaws), cube position / quaternion / velocity, grasp->cube, cube-vs-jaw yaw as sin/cos of 4x the
difference (the cube repeats every 90 deg), jaw contact flags, goal, cube->goal.
Goal and reward: `goal="carry"` (default; hold the cube still at the red ball) and `reward="sparse"` (default),
`"dense"` or `"cost"`, or your own: see [so101/goals/README.md](so101/goals/README.md). The goal decides
`success`; the reward may end the episode on it. `info` has `success`, `reward_terms`, `cube_to_goal`,
`grasped`, `lifted`, `self_collision`, `ground_collision`.

```
.venv/bin/python -m scripts.scripted_pick
.venv/bin/python -m scripts.scripted_pick --episodes 5 --render --speed 0.5
```

runs a hand-written pick (align above the cube, descend, close, lift and carry; retry on a drop) using only
the obs and action above, and exits 1 below 90% success. It's at 100% over 200 episodes, ~4.5 s per pick.
Its moves are speed- and acceleration-limited and the gripper ramps open and shut, which is also what
keeps it from knocking the cube.

```
.venv/bin/python -m scripts.scripted_toss
.venv/bin/python -m scripts.scripted_toss --episodes 5 --render --speed 0.5
```

picks the cube up the same way, then throws it: it carries the cube to 0.28 m out and 10 cm up, points
the gripper straight out with the jaws closing sideways (so nothing is above or below the cube), accelerates
straight up, and opens the jaws and brakes once the cube is moving at 1 m/s. The cube flies ~5 cm above the
jaws and falls back between them to the floor. It needs a bigger action step than the pick (`max_move` 0.08,
so up to 1.6 m/s); faster throws than 1 m/s don't work cleanly, as the servos top out at ~1.3 m/s and lag
their targets by ~2 steps, which carries the target to the top of the reach. 100% over 200 episodes.

**Smooth motion and viewing.** Each env step ramps the joint targets from the last step's to the new
ones (`ramp_ctrl`, on by default), like a servo's motion profile: without it the stiff servos lurch to each
new target 20 times a second. With `render_mode="human"` the window redraws at `view_fps` (60) and plays
back in real time, scaled by `playback_speed` (`--speed` in the script).

**Gripper pads.** MuJoCo collides a mesh as its convex hull, and the jaws' hulls bulge into the gap between
the fingers, so a held cube gets squeezed out. `so101.env.load_model` adds flat box pads on the jaws' real
inner faces and makes free bodies (the cube) collide with those instead of the two jaw meshes. Load scenes
with it, not `MjModel.from_xml_path`. The scene also uses elliptic friction cones (`impratio=10`) and a stiff,
grippy cube, all needed for a hold that doesn't slip.

## RL

PPO from [Stable-Baselines3](https://stable-baselines3.readthedocs.io), on the tasks in `so101.rl.TASKS`,
each an env plus the action space the policy acts in (tip-pose deltas, `TipActionWrapper` in delta mode,
0.1 rad and 2 cm per step, 1 cm for the cube tasks):
- `reach`: SO101Reach-v0, tip position only. A quick check that training works: 100% in ~100k steps (~1 min).
- `<goal>.<reward>`: SO101Pick-v0 with that goal and reward (tip pose and gripper), for every goal and
  reward in `so101/goals`: `carry.sparse`, `carry.dense`, `carry.cost`, `carry.staged`. A new reward file is a new task.

```
.venv/bin/python -m scripts.train --task reach --steps 500000
.venv/bin/python -m scripts.train --task carry.staged --steps 20000000
.venv/bin/python -m scripts.train --resume runs/carry.cost-20261028-120000 --steps 30000000   # carry on training
.venv/bin/tensorboard --logdir runs
.venv/bin/python -m scripts.evaluate --run runs/carry.cost-20261028-120000 --episodes 5 --render --speed 0.5
.venv/bin/python -m scripts.evaluate --scripted --task carry.cost                              # the baseline
```

- Training runs 8 envs in parallel processes (`--n-envs`), with the obs normalised (`VecNormalize`; its
  stats are saved next to each model and loaded with it).
- PPO stops an update's epochs early past KL 0.02 (`target_kl`), and the action noise is kept at least
  `--min-std` (0.2): without these, `carry.cost` updates ran at KL 1-2 and the noise shrank to ~0.05,
  and the policy stopped exploring. `carry.staged` starts half its resets from steps of scripted picks,
  decaying to none by `--start-decay` (0.75) of `--steps`.
- A run's folder, `runs/<task>-<timestamp>/` (or `--name`), has its `config.json`, TensorBoard logs,
  `checkpoints/` (every `--checkpoint-every` steps, and at the end or on Ctrl+C), `best_*` (best periodic
  eval so far, score in `best.json`) and `final_*`. `--resume` continues from the newest checkpoint, up to
  `--steps` in all.
- Evaluation (`so101.rl.evaluate`) runs the deterministic policy on fixed seeds from 1000 up (training
  never resets to them), the same during training (every `--eval-every` steps, `eval/*` in TensorBoard) and
  in `scripts.evaluate`, so runs compare. It reports success (the goal's), grasped and lifted, mean return,
  steps to success, collision steps, and the return split into the reward's terms.
  `scripts.evaluate --model` picks `best`, `final` or a checkpoint by step count.
- `--scripted` scores the scripted pick on a carry task: 100% success in ~110 steps (return 141 on
  `carry.dense`, -55 on `carry.cost`, 1.4 on `carry.staged`), the bar for a learned policy.

## MJX

The RL tasks also run in [MJX](https://mujoco.readthedocs.io/en/stable/mjx.html), MuJoCo in JAX: reset and
step are pure functions, so thousands of envs step together on a GPU. The code is the same everywhere:
JAX uses an NVIDIA GPU if it has one (Linux, see Setup) and the CPU otherwise, where `so101.mjx` has XLA
expose each core as a device so the envs are split over all of them.

```
.venv/bin/python -m scripts.train_mjx --task reach --steps 2000000
.venv/bin/python -m scripts.train_mjx --task carry.staged --steps 200000000
.venv/bin/python -m scripts.train_mjx --resume runs/carry.staged-mjx-20261028-120000 --steps 400000000
.venv/bin/python -m scripts.evaluate --run runs/carry.staged-mjx-20261028-120000 --render   # in the CPU sim
.venv/bin/python -m scripts.check_mjx                                                       # the port vs the CPU sim
```

- Same tasks, obs, actions, rewards and success as the CPU envs: `so101.mjx.env.Env(task)` is built from the
  CPU env and `TipActionWrapper` for the task and takes every setting from them, and each goal and reward
  in `so101/goals` has a JAX twin in `so101/mjx/goals.py` (a new one needs a twin; `check_mjx` compares them).
- What differs is collision geometry. MJX can't compile the arm's 13 collision meshes colliding with each
  other, so `so101/mjx/model.py` swaps them for fitted capsules and keeps only the contacts that matter:
  the cube with the floor, the jaw pads and the lower arm; the arm with the floor. Self-collision (for
  the rewards that charge it) is checked once per control step on box fits of the meshes, outside the
  physics; it agrees with the mesh model in 99% of random poses, arm-on-floor in 97.5%. The scripted
  pick still succeeds in MJX (10/10, `check_mjx`).
- `scripts.train_mjx` is PPO in JAX (`so101/mjx/ppo.py`) with the SB3 setup's policy, normalisation,
  `target_kl`, `--min-std` and scripted start states, but 2048 envs x 32 steps per update on a GPU
  (32 envs per core on the CPU). Rollout and update are one jitted function. Runs go in
  `runs/<task>-mjx-<timestamp>/` (`config.json`, `tb/`, `checkpoints/<steps>.pkl`, `best.pkl` + `best.json`,
  `final.pkl`); evals use 128 fixed episodes, not the CPU envs' seeds, so compare MJX runs with each other.
- `scripts.evaluate --run` plays an MJX run's policy in the CPU sim (full meshes, float64): the check that
  it transfers, and how to watch it.

## Real arms

Calibration, teleoperation, recording, training and rollout with LeRobot are in [REAL.md](REAL.md).
