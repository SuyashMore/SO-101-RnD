from so101.goals.base import CUBE_HALF, LIFT_HEIGHT, Reward, closeness, drag_cost

REACH, ORIENT, PICKUP, MOVE, HOLD = range(5)  # stages; potential = stage + progress in it, 0..5


class Staged(Reward):
    """Staged reward: each step pays phi(now) - phi(before) - time, minus costs.

    phi = stage + progress in that stage (0..1), with the stage the furthest one the state is in now:
        reach   always                                     progress: closeness of the jaws to the cube
        orient  jaws within `near` m of the cube, not      progress: closeness again, steeper (the last cm)
                shut narrower than the cube (`open_slack`)
        pickup  both jaws on the cube                      progress: `grasp_bonus`, then cube height up to
                                                           LIFT_HEIGHT for the rest
        move    lifted                                     progress: closeness of the cube to the target
        hold    at the target, grasped                     progress: held_for / hold_steps
    Any later stage is worth more than all of an earlier one (the grasp bonus keeps a grasp clear of a
    near-perfect orient: without it, closing the jaws earned ~0.05 and the policy hovered, jaws open), so stopping early never pays, and paying the
    change in phi makes going back (dropping the cube, shutting the jaws early) cost what it gained, so
    there's nothing to farm. Not discounted: gamma * phi(now) - phi(before) would charge (1 - gamma) * phi a
    step for being further along, so holding the grasped cube still would cost more than hovering beside
    it. The time cost covers what that opens up (gain a stage, lose it k steps later: nets 1 - 0.99^k, about
    0.01 k, under PPO's discount). Orient asks for open jaws around the cube but not for a pitch: side grasps
    work beyond ~0.24 m from the base. Its threshold is just under the cube's width, not over it: jaws
    closing on the cube never get narrower than it, so closing doesn't drop out of orient before both jaws
    touch (with "wider than the cube" it did, costing ~0.9, and the policy learned never to close), while
    jaws shut on nothing still do. Success ends the episode at phi = 5. Costs: self collision (the
    folded-arm poses a policy hides in when they aren't charged), the cube dragged along the floor, the arm
    on the floor."""
    terminates = True

    def __init__(self, time=0.01, near=0.02, open_slack=0.002, grasp_bonus=0.5, self_collision=0.05,
                 drag_weight=0.05, arm_floor=0.05):
        self.time, self.near, self.open_slack, self.grasp_bonus = time, near, open_slack, grasp_bonus
        self.self_collision, self.drag_weight, self.arm_floor = self_collision, drag_weight, arm_floor
        self._phi = None

    def reset(self):
        self._phi = None

    def potential(self, s, goal):
        p = goal.progress
        reach = s.to(s.grasp)
        if p.at_target and s.grasped:
            return HOLD + p.held_for / goal.hold_steps
        if s.lifted:
            return MOVE + closeness(s.to(goal.target))
        if s.grasped:
            lift = min(max((s.cube[2] - CUBE_HALF) / LIFT_HEIGHT, 0.0), 1.0)
            return PICKUP + self.grasp_bonus + (1 - self.grasp_bonus) * lift
        if reach < self.near and s.jaw_gap > 2 * CUBE_HALF - self.open_slack:
            return ORIENT + closeness(reach, scale=50)
        return REACH + closeness(reach)

    def __call__(self, s, goal):
        phi = self.potential(s, goal)
        prev = phi if self._phi is None else self._phi  # first step of an episode: nothing to compare with
        self._phi = phi
        terms = dict(progress=phi - prev, time=-self.time,
                     self_collision=-self.self_collision * s.self_collision,
                     drag=-drag_cost(s, self.drag_weight), arm_floor=-self.arm_floor * s.arm_on_floor)
        return sum(terms.values()), terms
