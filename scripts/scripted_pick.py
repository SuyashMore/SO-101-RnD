"""Hand-written pick through the RL action space: a check that SO101Pick-v0 is solvable as set up.

Uses only the policy's observation and action (TipActionWrapper with PoseIK, delta mode), so if this
succeeds, a policy with the same inputs and outputs can too. Exits 1 if the success rate is below
--min-success.

    .venv/bin/python -m scripts.scripted_pick
    .venv/bin/python -m scripts.scripted_pick --episodes 5 --render
    .venv/bin/python -m scripts.scripted_pick --episodes 5 --render --speed 0.5
"""

import argparse
import sys
import time
from collections import Counter

import gymnasium as gym
import numpy as np

import so101.pick  # noqa: F401  (registers SO101Pick-v0)
from so101.ik import PoseIK
from so101.pick import CUBE_HALF, OBS
from so101.wrappers import TipActionWrapper

MAX_MOVE = 0.01  # m per step
MAX_TURN = 0.1  # rad per step
OPEN = 0.42  # gripper open fraction: ~4.5 cm between the jaws, room for the 3 cm cube
HOVER = 0.04  # m above the cube's centre to line up before descending
GAIN = 0.5  # fraction of the remaining error to move each step; below 1 so the lagging arm doesn't overshoot
CLOSE_STEPS = 8  # steps to hold still once the jaws are told to shut, so they've closed before lifting
# smoothing, in action units (1 = MAX_MOVE / MAX_TURN per step)
SPEED = 0.6  # top speed: 6 mm and 0.06 rad per step (12 cm/s at 20 Hz)
ACCEL = 0.1  # most the move/turn command changes per step: full speed after 6 steps (0.3 s)
GRIP_RATE = 0.05  # most the gripper open fraction changes per step: open <-> shut in ~8 steps (0.4 s)
PITCH_TOL = 0.15  # rad from straight down that is good enough
ALIGN_PITCH = 1.0  # rad; line the jaws up with the cube once pitched down this far
ROLL_LIMIT = 1.3  # rad; inside TipActionWrapper's default roll_range of +-pi/2
GRIPPER_RANGE = (-0.17453, 1.74533)  # rad; the gripper actuator's ctrlrange (open fraction 0..1)


def make_env(render=False):
    env = gym.make("SO101Pick-v0", render_mode="human" if render else None)
    return TipActionWrapper(env, solver=PoseIK, mode="delta", max_move=MAX_MOVE, max_turn=MAX_TURN)


class ScriptedPick:
    """Approach above the cube pointing down with the jaws square to it, descend, close, lift straight up to
    the goal height; if the cube gets dropped, start over."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.phase, self.attempts, self._closing = "approach", 1, 0
        self._cmd = np.zeros(5)  # last move + turn command, for the acceleration limit
        self._grip = None  # last gripper command; None: take it from the obs on the first step

    def __call__(self, obs):
        grasp, cube, goal = obs[OBS["grasp"]], obs[OBS["cube_pos"]], obs[OBS["goal"]]
        pitch, roll = obs[-2:]  # TipActionWrapper appends the pose (x, y, z, pitch, roll) the joint targets give
        sin4, cos4 = obs[OBS["yaw_err"]]

        if self.phase == "lift" and not obs[OBS["contacts"]].any() and cube[2] < CUBE_HALF + 0.01:
            self.phase, self.attempts = "approach", self.attempts + 1  # dropped it
        if self.phase == "approach" and np.linalg.norm(cube + [0, 0, HOVER] - grasp) < 0.01:
            if abs(np.arctan2(sin4, cos4)) < 0.2 and abs(np.pi / 2 - pitch) <= PITCH_TOL:
                self.phase = "descend"
        elif self.phase == "descend" and np.linalg.norm(cube - grasp) < 0.002:
            self.phase, self._closing = "close", 0
        elif self.phase == "close" and self._grip == 0 and self._closing >= CLOSE_STEPS:
            self.phase = "lift"

        move, pitch_err, yaw_err, grip = np.zeros(3), 0.0, 0.0, OPEN
        if self.phase in ("approach", "descend"):
            move = cube + [0, 0, HOVER if self.phase == "approach" else 0] - grasp
            # pitch only needs to be near straight down; pushing for exactly pi/2 where it's out of reach makes
            # the IK give up position for it
            if abs(np.pi / 2 - pitch) > PITCH_TOL:
                pitch_err = np.pi / 2 - pitch
            # Square the jaws to the cube (roll turns them +1:1): the shortest turn, cube yaw - jaw yaw folded
            # into +-45 deg, or a quarter turn the other way if that would run into the roll limit. Only once
            # pointing down: before that the jaw yaw means nothing.
            if pitch > ALIGN_PITCH:
                yaw_err = np.arctan2(sin4, cos4) / 4
                if abs(roll + yaw_err) > ROLL_LIMIT:
                    yaw_err -= np.sign(yaw_err) * np.pi / 2
        elif self.phase == "close":  # hold still: moving while the jaws close pushes the cube out of them
            self._closing += self._grip == 0
            grip = 0.0
        elif self.phase == "lift":
            # straight up until it's clear of the floor: dragging it sideways along the floor pulls it out of the
            # jaws; then on to the goal (the cube may have been nudged off its start before the grasp)
            move, grip = goal - cube, 0.0
            if cube[2] < CUBE_HALF + 0.02:
                move[:2] = 0

        # P control, then capped in speed and acceleration so the arm eases in and out of each move
        want = np.clip(GAIN * np.r_[move / MAX_MOVE, np.array([pitch_err, yaw_err]) / MAX_TURN], -SPEED, SPEED)
        self._cmd += np.clip(want - self._cmd, -ACCEL, ACCEL)
        if self._grip is None:  # start from where the gripper is: angle -> open fraction over its range
            self._grip = float(np.clip((obs[OBS["qpos"]][5] - GRIPPER_RANGE[0]) / np.ptp(GRIPPER_RANGE), 0, 1))
        self._grip += float(np.clip(grip - self._grip, -GRIP_RATE, GRIP_RATE))
        return np.r_[self._cmd, self._grip].astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render", action="store_true", help="watch it in a window, in real time")
    p.add_argument("--speed", type=float, default=1.0, help="with --render: playback speed (0.5 = half speed)")
    p.add_argument("--min-success", type=float, default=0.9, help="exit 1 below this success rate")
    args = p.parse_args()

    env, policy = make_env(args.render), ScriptedPick()
    results, collisions = Counter(), Counter()
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        policy.reset()
        done = False
        while not done:
            step_start = time.time()
            obs, _, terminated, truncated, info = env.step(policy(obs))
            if args.render:  # the viewer draws as fast as it can; hold each step for its sim time
                time.sleep(max(0.0, env.unwrapped.dt / args.speed - (time.time() - step_start)))
            done = terminated or truncated
            collisions["self"] += info["self_collision"]
            collisions["ground"] += info["ground_collision"]
        # success means still holding the cube at the goal when the episode ends
        outcome = "success" if info["success"] else f"failed in {policy.phase}"
        tries = f", {policy.attempts} attempts" if policy.attempts > 1 else ""
        results[outcome] += 1
        print(f"episode {ep:3d}: {outcome:20s} cube {obs[OBS['cube_pos']].round(3)}, "
              f"{info['cube_to_goal'] * 100:.1f} cm from goal, grasped={info['grasped']}{tries}")
    env.close()

    rate = results["success"] / args.episodes
    print(f"\nsuccess {rate:.0%} ({dict(results)}); steps with self collision {collisions['self']}, "
          f"ground collision {collisions['ground']}")
    sys.exit(0 if rate >= args.min_success else 1)


if __name__ == "__main__":
    main()
