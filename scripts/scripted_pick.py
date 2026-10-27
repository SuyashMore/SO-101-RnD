"""Hand-written pick through the RL action space: a check that SO101Pick-v0 is solvable as set up.

It sees only what a policy would (the observation) and acts only as a policy would (TipActionWrapper
with PoseIK in delta mode: small moves and turns of the gripper, plus how far it's open). So if this
picks the cube up, a learned policy can too. Exits 1 if the success rate is below --min-success.

The strategy, one phase at a time:
  1. approach  move above the cube, point the gripper down and turn the jaws square to the cube
  2. descend   lower the open jaws around the cube
  3. close     hold still and close the jaws
  4. lift      raise the cube straight up off the floor, then carry it to the goal
If the cube is dropped, it starts again from 1.

    .venv/bin/python -m scripts.scripted_pick
    .venv/bin/python -m scripts.scripted_pick --episodes 5 --render --speed 0.5
"""

import argparse
import sys
from collections import Counter
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

import so101.pick  # noqa: F401  (registers SO101Pick-v0)
from so101.ik import PoseIK
from so101.pick import CUBE_HALF, OBS
from so101.wrappers import TipActionWrapper

# Action space: each step moves the gripper up to MAX_MOVE and turns it up to MAX_TURN
MAX_MOVE = 0.01  # m
MAX_TURN = 0.1  # rad

# Grasp
OPEN = 0.42  # gripper open fraction while approaching: ~4.5 cm between the jaws, for the 3 cm cube
GRIPPER_RANGE = (-0.17453, 1.74533)  # rad, the gripper's ctrlrange: open fraction 0 .. 1
HOVER = 0.04  # m above the cube to line up at before descending
GRASP_HEIGHT = 0.004  # m above the cube's centre to stop the descent at: the moving jaw's tip dips ~7 mm as it shuts
DOWN = np.pi / 2  # pitch pointing straight down
PITCH_TOL = 0.15  # rad off straight down that's good enough (exactly down is out of reach in places)
ALIGN_FROM_PITCH = 1.0  # rad; start squaring the jaws to the cube once pitched down this far
ROLL_LIMIT = 1.3  # rad; never aim the roll past this (the wrapper's limit is pi/2)
CLOSE_STEPS = 8  # steps to wait once the jaws are told to shut, so they've closed before lifting
CLEAR_HEIGHT = 0.02  # m off the floor before the lift may also move sideways

# Motion: a proportional controller, limited in speed and acceleration so moves ease in and out.
# Speeds are fractions of MAX_MOVE / MAX_TURN per step.
GAIN = 0.5  # fraction of the remaining distance to cover each step
TOP_SPEED = 0.6  # 6 mm / 0.06 rad per step = 12 cm/s at 20 Hz
ACCEL = 0.1  # change in speed per step: full speed after 6 steps (0.3 s)
GRIP_RATE = 0.05  # change in open fraction per step: open <-> shut in ~8 steps (0.4 s)


def make_env(render=False, speed=1.0, max_move=MAX_MOVE, max_steps=None):
    env = gym.make("SO101Pick-v0", render_mode="human" if render else None, playback_speed=speed,
                   max_episode_steps=max_steps)
    return TipActionWrapper(env, solver=PoseIK, mode="delta", max_move=max_move, max_turn=MAX_TURN)


@dataclass
class View:
    """The parts of the observation the script uses."""
    grasp: np.ndarray  # point between the jaws (m)
    cube: np.ndarray  # cube centre (m)
    cube_velocity: np.ndarray  # m/s
    goal: np.ndarray  # where the cube should end up (m)
    pitch: float  # gripper angle below horizontal (rad)
    roll: float  # wrist roll (rad)
    jaw_misalignment: float  # cube yaw - jaw yaw, folded into +-45 deg (the cube repeats every 90 deg)
    touching: bool  # either jaw touching the cube
    open_fraction: float  # how far the gripper is open, 0 .. 1

    @classmethod
    def of(cls, obs):
        sin4, cos4 = obs[OBS["yaw_err"]]
        gripper_angle = obs[OBS["qpos"]][5]
        return cls(
            grasp=obs[OBS["grasp"]],
            cube=obs[OBS["cube_pos"]],
            cube_velocity=obs[OBS["cube_vel"]],
            goal=obs[OBS["goal"]],
            pitch=obs[-2],  # TipActionWrapper appends the commanded pose: x, y, z, pitch, roll
            roll=obs[-1],
            jaw_misalignment=np.arctan2(sin4, cos4) / 4,
            touching=bool(obs[OBS["contacts"]].any()),
            open_fraction=float(np.clip((gripper_angle - GRIPPER_RANGE[0]) / np.ptp(GRIPPER_RANGE), 0, 1)),
        )


@dataclass
class Command:
    """What a phase asks for this step, before smoothing."""
    move: np.ndarray  # m, how far to move the grasp point (or the held cube)
    pitch: float = 0.0  # rad to pitch down
    roll: float = 0.0  # rad to roll
    grip: float = OPEN  # open fraction


class ScriptedPick:
    def __init__(self, max_move=MAX_MOVE):
        # the env's action step may be bigger than MAX_MOVE (e.g. for a throw); the motion stays the same
        self._action_scale = np.r_[[MAX_MOVE / max_move] * 3, 1.0, 1.0]
        self.reset()

    def reset(self):
        self.phase, self.attempts = "approach", 1
        self._closed_for = 0  # steps the jaws have been told to shut
        self._velocity = np.zeros(5)  # last move + turn, for the acceleration limit
        self._grip = None  # last open fraction sent; None until the first step
        self._roll_aim = None  # roll the jaws are being turned to

    def __call__(self, obs):
        view = View.of(obs)
        self._update_phase(view)
        command = getattr(self, "_" + self.phase)(view)
        return self._smooth(command, view)

    # Phases

    def _update_phase(self, v):
        if self.phase == "approach":
            above = np.linalg.norm(v.cube + [0, 0, HOVER] - v.grasp) < 0.01
            lined_up = abs(v.jaw_misalignment) < 0.05 and abs(DOWN - v.pitch) <= PITCH_TOL
            if above and lined_up:
                self.phase = "descend"
        elif self.phase == "descend":
            if np.linalg.norm(v.cube + [0, 0, GRASP_HEIGHT] - v.grasp) < 0.002:
                self.phase, self._closed_for = "close", 0
        elif self.phase == "close":
            if self._grip == 0 and self._closed_for >= CLOSE_STEPS:
                self.phase = "lift"
        elif self.phase == "lift":
            dropped = not v.touching and v.cube[2] < CUBE_HALF + 0.01
            if dropped:
                self.phase, self.attempts = "approach", self.attempts + 1

    def _approach(self, v):
        return Command(move=v.cube + [0, 0, HOVER] - v.grasp, pitch=self._pitch_down(v), roll=self._square_jaws(v))

    def _descend(self, v):
        return Command(move=v.cube + [0, 0, GRASP_HEIGHT] - v.grasp, pitch=self._pitch_down(v),
                       roll=self._square_jaws(v))

    def _close(self, v):
        # hold still: moving while the jaws close pushes the cube out from between them
        self._closed_for += self._grip == 0
        return Command(move=np.zeros(3), grip=0.0)

    def _lift(self, v):
        # The cube may have been nudged off its start, so steer the cube itself to the goal. But only straight
        # up until it's clear of the floor: dragging it along the floor pulls it out of the jaws.
        move = v.goal - v.cube
        if v.cube[2] < CUBE_HALF + CLEAR_HEIGHT:
            move[:2] = 0
        return Command(move=move, grip=0.0)

    # Helpers

    @staticmethod
    def _pitch_down(v):
        """Turn toward pointing straight down, but stop within PITCH_TOL: where exactly down is out of reach,
        pushing for it makes the IK give up position instead and the arm stalls."""
        error = DOWN - v.pitch
        return error if abs(error) > PITCH_TOL else 0.0

    def _square_jaws(self, v):
        """Roll that squares the jaws to the cube's faces (roll turns the jaws 1:1). Any of the four rolls a
        quarter turn apart will do; aim for the one inside the roll limit that's nearest the last aim (at
        first, nearest the current roll), so the aim never jumps between them. Only once pointing down;
        before that, the jaw's yaw means nothing."""
        if v.pitch < ALIGN_FROM_PITCH:
            self._roll_aim = None
            return 0.0
        options = v.roll + v.jaw_misalignment + np.pi / 2 * np.arange(-3, 4)
        options = options[np.abs(options) <= ROLL_LIMIT]
        reference = v.roll if self._roll_aim is None else self._roll_aim
        self._roll_aim = options[np.argmin(np.abs(options - reference))]
        return self._roll_aim - v.roll

    def _smooth(self, command, v):
        """Command -> action: proportional, then limited in speed, acceleration and gripper rate."""
        wanted = GAIN * np.r_[command.move / MAX_MOVE, command.pitch / MAX_TURN, command.roll / MAX_TURN]
        wanted = np.clip(wanted, -TOP_SPEED, TOP_SPEED)
        self._velocity += np.clip(wanted - self._velocity, -ACCEL, ACCEL)
        if self._grip is None:
            self._grip = v.open_fraction  # start from where the gripper is
        self._grip += float(np.clip(command.grip - self._grip, -GRIP_RATE, GRIP_RATE))
        return self._action()

    def _action(self):
        """The action for the current velocity (in fractions of MAX_MOVE / MAX_TURN) and open fraction."""
        return np.r_[self._velocity * self._action_scale, self._grip].astype(np.float32)


def run_episode(env, policy, seed):
    """Run one episode; return its last info, observation and collision step counts."""
    obs, _ = env.reset(seed=seed)
    policy.reset()
    collisions = Counter()
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
        collisions["self"] += info["self_collision"]
        collisions["ground"] += info["ground_collision"]
    return info, obs, collisions


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render", action="store_true", help="watch it in a window, in real time")
    p.add_argument("--speed", type=float, default=1.0, help="with --render: playback speed (0.5 = half speed)")
    p.add_argument("--min-success", type=float, default=0.9, help="exit 1 below this success rate")
    args = p.parse_args()

    env, policy = make_env(args.render, args.speed), ScriptedPick()
    results, collisions = Counter(), Counter()
    for ep in range(args.episodes):
        info, obs, ep_collisions = run_episode(env, policy, args.seed + ep)
        collisions += ep_collisions
        # success: still holding the cube at the goal when the episode ends
        outcome = "success" if info["success"] else f"failed in {policy.phase}"
        results[outcome] += 1
        tries = f", {policy.attempts} attempts" if policy.attempts > 1 else ""
        print(f"episode {ep:3d}: {outcome:20s} cube {obs[OBS['cube_pos']].round(3)}, "
              f"{info['cube_to_goal'] * 100:.1f} cm from goal, grasped={info['grasped']}{tries}")
    env.close()

    rate = results["success"] / args.episodes
    print(f"\nsuccess {rate:.0%} ({dict(results)}); steps with self collision {collisions['self']}, "
          f"ground collision {collisions['ground']}")
    sys.exit(0 if rate >= args.min_success else 1)


if __name__ == "__main__":
    main()
