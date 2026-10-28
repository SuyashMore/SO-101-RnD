"""What every goal and reward builds on. See README.md in this folder."""

from dataclasses import dataclass

import numpy as np

CUBE_HALF = 0.015  # m; matches the cube geom in reach_scene.xml
LIFT_HEIGHT = 0.02  # m of air under the cube for it to count as lifted


@dataclass(frozen=True)
class CubeState:
    """Snapshot after a step, for goals and rewards (m, m/s, world frame)."""
    grasp: np.ndarray  # point between the jaws
    cube: np.ndarray  # cube centre
    cube_mat: np.ndarray  # cube orientation, 3x3
    cube_velocity: np.ndarray
    jaw_contacts: tuple  # (fixed jaw, moving jaw) touching the cube
    cube_on_floor: bool
    arm_on_floor: bool
    pointing_down: float = 0.0  # how much fingertips point downward in world frame (-1..1)
    self_collision: bool = False  # arm touching itself
    jaw_gap: float = 0.0  # m between the jaw pads' inner faces (~0.5 cm shut, ~9 cm fully open)

    @property
    def grasped(self):
        return all(self.jaw_contacts)

    @property
    def lifted(self):
        return self.grasped and self.cube[2] - CUBE_HALF > LIFT_HEIGHT

    @property
    def speed(self):
        return float(np.linalg.norm(self.cube_velocity))

    @property
    def floor_speed(self):
        """Horizontal speed while on the floor (sliding), else 0."""
        return float(np.linalg.norm(self.cube_velocity[:2])) if self.cube_on_floor else 0.0

    def to(self, point):
        return float(np.linalg.norm(point - self.cube))


class Goal:
    """A task: where the target is, how far along the cube is, and when it's done.

    Each step `update` computes `progress`: the goal's shared artefacts (distances, closeness, flags,
    counters), a dataclass per goal. Rewards read it and add their own logic, so they all measure the
    same things the same way. `success` is the goal's, not the reward's, so every reward for a goal is
    judged alike; it latches (once done, the episode is a success). `rewards` maps names to Reward classes.
    """
    rewards = {}
    extra_obs = 0  # size of observe()'s output, appended to the env's obs

    def __init__(self):
        self.target = np.zeros(3)  # target position for the cube's centre
        self.success = False
        self.progress = None

    def reset(self, rng, sample_spot, cube):
        """New episode: sample the target. `sample_spot()` gives a random (x, y) in the cube's area; `cube`
        is where the cube starts."""
        self.success = False

    def update(self, s):
        """After each step, before the reward: set `progress` (and `success`)."""

    def observe(self, s):
        """Goal info the policy needs beyond the target position (which every obs has)."""
        return np.zeros(0)


class Reward:
    """Reward for a goal. `terminates`: end the episode when the goal succeeds."""
    terminates = False

    def reset(self):
        pass

    def __call__(self, s, goal):
        """-> (reward, terms): terms are the named parts it was summed from, for logs."""
        raise NotImplementedError


def closeness(distance, scale=5.0):
    """1 at 0, ~0 by 3 / scale; steepest close in."""
    return 1 - np.tanh(scale * distance)


def drag_cost(s, weight=0.25, start=0.02, full=0.1):
    """Cost of the cube sliding on the floor: 0 below `start` m/s, `weight` from `full` m/s."""
    return weight * np.clip((s.floor_speed - start) / (full - start), 0.0, 1.0)

