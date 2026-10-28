from so101.goals.base import Reward, drag_cost


class Cost(Reward):
    """Every step costs until the goal is done, which ends the episode, so faster is better:
        holding at the target: 0
        else: (reach + grasped + place) / 4 - 1        (-1..-0.25)
        always: - drag_cost (cube sliding on the floor, up to 0.25) - arm_floor if the arm touches the floor
    Holding pays nothing extra: with the episode ending on success, a bonus per held step would teach
    it to hover just short of done."""
    terminates = True

    def __init__(self, drag_weight=0.25, arm_floor=0.05):
        self.drag_weight, self.arm_floor = drag_weight, arm_floor

    def __call__(self, s, goal):
        p = goal.progress
        terms = {} if p.holding else dict(reach=p.reach / 4, grasp=p.grasped / 4, place=p.place / 4, time=-1.0)
        terms["drag"] = -drag_cost(s, self.drag_weight)
        terms["arm_floor"] = -self.arm_floor * s.arm_on_floor
        return sum(terms.values()), terms
