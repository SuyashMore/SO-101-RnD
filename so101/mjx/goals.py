"""so101.goals' goals and rewards as pure JAX functions, for the MJX env.

Each is the twin of a Python class there and takes its settings from an instance of it, so
`functools.partial(Cost, drag_weight=0.5)` configures both backends alike. A new goal or reward needs a
twin here too (registered in GOALS / REWARDS by its class); tests/test_mjx.py checks each twin against
the original on recorded episodes.
"""

from typing import NamedTuple

import jax
import jax.numpy as jp

from so101.goals import CUBE_HALF, LIFT_HEIGHT
from so101.goals.carry import CarryGoal, Cost, Dense, Sparse, Staged
from so101.goals.carry.staged import HOLD, MOVE, ORIENT, PICKUP, REACH
from so101.goals.lift import LiftGoal, Simple


class CubeState(NamedTuple):
    """so101.goals.CubeState as arrays (a batch of them under vmap)."""
    grasp: jax.Array
    cube: jax.Array
    cube_mat: jax.Array
    cube_velocity: jax.Array
    fixed_hit: jax.Array
    moving_hit: jax.Array
    cube_on_floor: jax.Array
    arm_on_floor: jax.Array
    pointing_down: jax.Array
    self_collision: jax.Array
    jaw_gap: jax.Array

    @property
    def grasped(self):
        return self.fixed_hit & self.moving_hit

    @property
    def lifted(self):
        return self.grasped & (self.cube[2] - CUBE_HALF > LIFT_HEIGHT)

    @property
    def speed(self):
        return jp.linalg.norm(self.cube_velocity)

    @property
    def floor_speed(self):
        return jp.where(self.cube_on_floor, jp.linalg.norm(self.cube_velocity[:2]), 0.0)

    def to(self, point):
        return jp.linalg.norm(point - self.cube)


class GoalState(NamedTuple):
    target: jax.Array  # (3,)
    success: jax.Array  # latched
    held_for: jax.Array  # consecutive steps holding (carry) or held up (lift)
    phi: jax.Array  # Staged's potential last step; nan before the first


def closeness(distance, scale=5.0):
    return 1 - jp.tanh(scale * distance)


def drag_cost(s, weight=0.25, start=0.02, full=0.1):
    return weight * jp.clip((s.floor_speed - start) / (full - start), 0.0, 1.0)


def _new(target):
    return GoalState(target=target, success=jp.array(False), held_for=jp.array(0, jp.int32), phi=jp.array(jp.nan, jp.float32))


# Goals: reset(goal, rng, sample_spot, cube) -> GoalState; update(goal, g, s) -> (GoalState, progress dict)

def carry_reset(goal, rng, sample_spot, cube):
    k1, k2 = jax.random.split(rng)
    return _new(jp.append(sample_spot(k1), CUBE_HALF + jax.random.uniform(k2, (), minval=goal.height[0],
                                                                           maxval=goal.height[1])))


def carry_update(goal, g, s):
    at_target = s.to(g.target) < goal.success_dist
    holding = at_target & s.grasped & (s.speed < goal.hold_speed)
    held_for = jp.where(holding, g.held_for + 1, 0)
    p = dict(reach=closeness(s.to(s.grasp)), place=s.grasped * closeness(s.to(g.target)), grasped=s.grasped,
             at_target=at_target, holding=holding, held_for=held_for)
    return g._replace(held_for=held_for, success=g.success | (held_for >= goal.hold_steps)), p


def lift_reset(goal, rng, sample_spot, cube):
    return _new(cube + jp.array([0.0, 0.0, goal.height + 0.01]))


def lift_update(goal, g, s):
    height = s.grasped * jp.clip((s.cube[2] - CUBE_HALF) / goal.height, 0.0, 1.0)
    held_for = jp.where(height >= 1.0, g.held_for + 1, 0)
    p = dict(reach=closeness(s.to(s.grasp)), grasped=s.grasped, height=height, held_for=held_for)
    return g._replace(held_for=held_for, success=g.success | (held_for >= goal.hold_steps)), p


GOALS = {CarryGoal: (carry_reset, carry_update), LiftGoal: (lift_reset, lift_update)}


# Rewards: fn(reward, goal, g, p, s) -> (GoalState, reward, terms); the GoalState carries Staged's phi

def sparse(r, goal, g, p, s):
    at = p["at_target"].astype(jp.float32)
    return g, at, dict(at_target=at)


def dense(r, goal, g, p, s):
    at = p["at_target"]
    terms = dict(reach=p["reach"] / 4, grasp=p["grasped"] / 4, place=p["place"] / 4)
    terms = {k: jp.where(at, 0.0, v) for k, v in terms.items()} | dict(at_target=at * 1.0)
    return g, sum(terms.values()), terms


def cost(r, goal, g, p, s):
    pitch = r.pitch_weight * p["reach"] * jp.maximum(0.0, s.pointing_down)
    working = dict(reach=p["reach"] / 4, pitch=pitch, grasp=p["grasped"] / 4, place=p["place"] / 4, time=-1.0)
    terms = {k: jp.where(p["holding"], 0.0, v) for k, v in working.items()}
    terms["drag"] = -drag_cost(s, r.drag_weight)
    terms["arm_floor"] = -r.arm_floor * s.arm_on_floor
    return g, sum(terms.values()), terms


def staged(r, goal, g, p, s):
    reach = s.to(s.grasp)
    lift = jp.clip((s.cube[2] - CUBE_HALF) / LIFT_HEIGHT, 0.0, 1.0)
    orient = (reach < r.near) & (s.jaw_gap > 2 * CUBE_HALF - r.open_slack)
    phi = jp.select(
        [p["at_target"] & s.grasped, s.lifted, s.grasped, orient],
        [HOLD + p["held_for"] / goal.hold_steps, MOVE + closeness(s.to(g.target)),
         PICKUP + r.grasp_bonus + (1 - r.grasp_bonus) * lift, ORIENT + closeness(reach, scale=50)],
        REACH + closeness(reach))
    prev = jp.where(jp.isnan(g.phi), phi, g.phi)
    terms = dict(progress=phi - prev, time=-r.time * jp.ones(()), self_collision=-r.self_collision * s.self_collision,
                 drag=-drag_cost(s, r.drag_weight), arm_floor=-r.arm_floor * s.arm_on_floor)
    return g._replace(phi=phi), sum(terms.values()), terms


def simple(r, goal, g, p, s):
    terms = dict(reach=p["reach"], grasp=p["grasped"] * 1.0, lift=2.0 * p["height"],
                 self_collision=-r.self_collision * s.self_collision)
    return g, sum(terms.values()), terms


REWARDS = {Sparse: sparse, Dense: dense, Cost: cost, Staged: staged, Simple: simple}


def twins(goal, reward):
    """(reset, update, reward fn) for Python goal and reward instances."""
    for cls, fns in GOALS.items():
        if isinstance(goal, cls):
            break
    else:
        raise NotImplementedError(f"no JAX twin of goal {type(goal).__name__}: add one to so101/mjx/goals.py")
    for rcls, rfn in REWARDS.items():
        if isinstance(reward, rcls):
            return (*fns, rfn)
    raise NotImplementedError(f"no JAX twin of reward {type(reward).__name__}: add one to so101/mjx/goals.py")
