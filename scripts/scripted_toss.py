"""Hand-written pick and toss: pick the cube up as scripted_pick does, then throw it straight up.

The jaws grip the cube from the sides, so once the gripper points straight out there's nothing above
or below the cube: it flies up out of the open jaws and falls back down between them. The phases
after scripted_pick's approach, descend and close:
  4. lift      raise the cube off the floor, then turn the gripper to point straight out at the wind-up point
  5. throw     accelerate straight up
  6. release   once the cube is up to speed, open the jaws and brake
  7. watch     hold still, jaws open, while the cube flies up and falls back to the floor
It throws through the same tip-pose action space as scripted_pick, with a bigger step (MAX_MOVE is
far too slow for a throw). Exits 1 if fewer than --min-success of the tosses rise MIN_RISE.

    .venv/bin/python -m scripts.scripted_toss
    .venv/bin/python -m scripts.scripted_toss --episodes 5 --render --speed 0.5
"""

import argparse
import sys
from collections import Counter

import numpy as np

from scripts.scripted_pick import CLEAR_HEIGHT, MAX_MOVE, Command, ScriptedPick, View, make_env
from so101.pick import CUBE_HALF, OBS

TOSS_MAX_MOVE = 0.08  # m; the action step for this script, room for 1.6 m/s at 20 Hz
DT = 0.05  # s per step (20 Hz control)

# Wind-up: where the cube is thrown from, in the direction of where it was picked up. Pointing out puts
# the wrist ~10 cm behind the cube, so closer in than ~0.26 m the arm is folded against its joint limits.
WINDUP_RADIUS = 0.28  # m from the base
WINDUP_HEIGHT = 0.10  # m
TURN_FROM_HEIGHT = 0.05  # m; turn the gripper to point out only once the cube is this high
TURN_WITHIN = 0.03  # m ... and this close to the wind-up point horizontally
ROLL_SIDEWAYS = np.pi / 2  # wrist roll (either sign) at which the jaws close sideways when pointing out

# Throw: speeds in m/s, accelerations in m/s^2
THROW_SPEED = 1.0  # cube speed to let go at: it then rises v^2 / 2g = 5 cm
THROW_ACCEL = 15.0  # commanded; the arm lags its targets by ~2 steps, so the cube gets up to speed ~10 cm higher
BRAKE = 25.0  # well over g, so the jaws fall away below the cube
MIN_RISE = 0.04  # m above where the jaws let go for a toss to count


class ScriptedToss(ScriptedPick):
    def __init__(self):
        super().__init__(max_move=TOSS_MAX_MOVE)

    def reset(self):
        super().reset()
        self._speed = 0.0  # m/s, upward, commanded during the throw
        self.let_go_height = None  # cube height on the first step the jaws no longer touch it

    def __call__(self, obs):
        view = View.of(obs)
        self._update_phase(view)
        if self.phase in ("throw", "release"):
            return self._throw(view)
        command = getattr(self, "_" + self.phase)(view)
        return self._smooth(command, view)

    # Phases

    def _update_phase(self, v):
        super()._update_phase(v)  # approach -> descend -> close -> lift, and back to approach on a drop
        if self.phase == "lift" and self._wound_up(v):
            self.phase, self._speed = "throw", 0.0
        elif self.phase == "throw" and v.cube_velocity[2] >= THROW_SPEED:  # the cube's speed, not the command's
            self.phase = "release"
        elif self.phase == "release" and self._speed == 0:
            self.phase = "watch"
        if self.phase in ("release", "watch") and self.let_go_height is None and not v.touching:
            self.let_go_height = v.cube[2]

    def _lift(self, v):
        # straight up off the floor, then to the wind-up point, turning to point out (jaws sideways) near it
        command = Command(move=self._windup(v) - v.cube, grip=0.0)
        if v.cube[2] < CUBE_HALF + CLEAR_HEIGHT:
            command.move[:2] = 0
        if v.cube[2] > TURN_FROM_HEIGHT and np.linalg.norm(command.move[:2]) < TURN_WITHIN:
            command.pitch = -v.pitch
            command.roll = np.copysign(ROLL_SIDEWAYS, v.roll) - v.roll
        return command

    def _watch(self, v):
        return Command(move=np.zeros(3), grip=1.0)

    def _throw(self, v):
        """Throw and release: straight up at a set speed profile, past _smooth's speed limits."""
        if self.phase == "throw":
            self._speed = min(self._speed + THROW_ACCEL * DT, THROW_SPEED)
        else:
            self._speed = max(self._speed - BRAKE * DT, 0.0)
            self._grip = 1.0  # all at once: easing the jaws open would drag on the cube
        self._velocity[:] = 0
        self._velocity[2] = self._speed * DT / MAX_MOVE
        return self._action()

    # Helpers

    @staticmethod
    def _windup(v):
        """The wind-up point: WINDUP_RADIUS out in the cube's direction, WINDUP_HEIGHT up."""
        heading = np.arctan2(v.cube[1], v.cube[0])
        return np.r_[WINDUP_RADIUS * np.cos(heading), WINDUP_RADIUS * np.sin(heading), WINDUP_HEIGHT]

    def _wound_up(self, v):
        """Holding the cube at the wind-up point, pointing out with the jaws sideways, and settled there."""
        at_windup = np.linalg.norm(self._windup(v) - v.cube) < 0.005
        pointing_out = abs(v.pitch) < 0.1 and abs(abs(v.roll) - ROLL_SIDEWAYS) < 0.05
        settled = np.abs(self._velocity).max() < 0.05
        return at_windup and pointing_out and settled and v.touching


def _at_rest(obs):
    """Cube still on the floor (on any face: it may land tumbled)."""
    return obs[OBS["cube_pos"]][2] < CUBE_HALF + 0.005 and np.linalg.norm(obs[OBS["cube_vel"]]) < 0.01


def run_episode(env, policy, seed):
    """Run one episode, until the tossed cube has landed and come to rest; return how high it rose above
    where it was let go (None if it never was), with the last observation."""
    obs, _ = env.reset(seed=seed)
    policy.reset()
    apex, done = None, False
    while not done:
        obs, _, terminated, truncated, _ = env.step(policy(obs))
        done = terminated or truncated
        height = obs[OBS["cube_pos"]][2]
        if policy.let_go_height is not None:
            apex = height if apex is None else max(apex, height)
            done |= _at_rest(obs) and apex - height > 0.02  # resting, after the flight (not before it starts)
    return (None if apex is None else apex - policy.let_go_height), obs


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render", action="store_true", help="watch it in a window, in real time")
    p.add_argument("--speed", type=float, default=1.0, help="with --render: playback speed (0.5 = half speed)")
    p.add_argument("--min-success", type=float, default=0.9, help="exit 1 below this success rate")
    args = p.parse_args()

    env, policy = make_env(args.render, args.speed, max_move=TOSS_MAX_MOVE, max_steps=400), ScriptedToss()
    results = Counter()
    for ep in range(args.episodes):
        rise, obs = run_episode(env, policy, args.seed + ep)
        if rise is None:
            outcome, detail = f"failed in {policy.phase}", f"cube {obs[OBS['cube_pos']].round(3)}"
        else:
            outcome = "success" if rise >= MIN_RISE else "too low"
            detail = f"rose {rise * 100:.1f} cm after leaving the jaws at {policy.let_go_height * 100:.1f} cm"
        results[outcome] += 1
        tries = f", {policy.attempts} attempts" if policy.attempts > 1 else ""
        print(f"episode {ep:3d}: {outcome:20s} {detail}{tries}")
    env.close()

    rate = results["success"] / args.episodes
    print(f"\nsuccess {rate:.0%} ({dict(results)})")
    sys.exit(0 if rate >= args.min_success else 1)


if __name__ == "__main__":
    main()
