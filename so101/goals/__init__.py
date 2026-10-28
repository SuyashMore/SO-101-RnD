"""Goals for the cube env, each with rewards to compare. See README.md."""

from so101.goals.base import CUBE_HALF, LIFT_HEIGHT, CubeState, Goal, Reward  # noqa: F401
from so101.goals.carry import CarryGoal
from so101.goals.lift import LiftGoal

GOALS = dict(carry=CarryGoal, lift=LiftGoal)
