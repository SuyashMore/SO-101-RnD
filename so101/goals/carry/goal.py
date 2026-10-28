"""Carry: pick the cube up and hold it still at a point in the air."""

from dataclasses import dataclass

import numpy as np

from so101.goals.base import CUBE_HALF, Goal, closeness


@dataclass
class CarryProgress:
    reach: float  # 0..1, jaws to the cube
    place: float  # 0..1, cube to the target, while grasped (0 otherwise)
    grasped: bool
    at_target: bool  # within success_dist (held or not)
    holding: bool  # at the target, grasped and still
    held_for: int  # consecutive holding steps


class CarryGoal(Goal):
    """Target: anywhere over the cube's area, `height` m up. Done: held there for `hold_steps` steps
    (within `success_dist`, both jaws on, slower than `hold_speed`)."""

    def __init__(self, height=(0.05, 0.15), success_dist=0.02, hold_steps=10, hold_speed=0.05):
        super().__init__()
        self.height, self.success_dist = height, success_dist
        self.hold_steps, self.hold_speed = hold_steps, hold_speed

    def reset(self, rng, sample_spot, cube):
        super().reset(rng, sample_spot, cube)
        self.target = np.r_[sample_spot(), CUBE_HALF + rng.uniform(*self.height)]
        self.progress = None

    def update(self, s):
        at_target = s.to(self.target) < self.success_dist
        holding = at_target and s.grasped and s.speed < self.hold_speed
        held_for = self.progress.held_for + 1 if holding and self.progress else int(holding)
        self.progress = CarryProgress(reach=closeness(s.to(s.grasp)), place=s.grasped * closeness(s.to(self.target)),
                                      grasped=s.grasped, at_target=at_target, holding=holding, held_for=held_for)
        self.success |= held_for >= self.hold_steps
