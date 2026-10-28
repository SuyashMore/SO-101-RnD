"""Lift: pick the cube up off the floor. No target to carry it to."""

from dataclasses import dataclass

import numpy as np

from so101.goals.base import CUBE_HALF, Goal, closeness


@dataclass
class LiftProgress:
    reach: float  # 0..1, jaws to the cube
    grasped: bool
    height: float  # 0..1, cube's lift off the floor while grasped, up to `height` m (0 when not grasped)
    held_for: int  # consecutive steps grasped at full height


class LiftGoal(Goal):
    """Done when the cube has been held `height` m off the floor (both jaws on) for `hold_steps` steps.

    `target`, straight above where the cube started, is only for the obs and the scripted pick (which
    lifts toward it); nothing scores it."""

    def __init__(self, height=0.05, hold_steps=5):
        super().__init__()
        self.height, self.hold_steps = height, hold_steps

    def reset(self, rng, sample_spot, cube):
        super().reset(rng, sample_spot, cube)
        self.target = cube + [0, 0, self.height + 0.01]
        self.progress = None

    def update(self, s):
        height = s.grasped * min(max((s.cube[2] - CUBE_HALF) / self.height, 0.0), 1.0)
        up = height >= 1.0
        held_for = self.progress.held_for + 1 if up and self.progress else int(up)
        self.progress = LiftProgress(reach=closeness(s.to(s.grasp)), grasped=s.grasped, height=height,
                                     held_for=held_for)
        self.success |= held_for >= self.hold_steps
