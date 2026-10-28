from so101.goals.base import Reward


class Dense(Reward):
    """Staged, 0..1 per step, fixed-length episodes:
        at the target: 1
        else: (reach + grasped + place) / 4     (0..0.75)
    Each stage pays more than the last can. Weak spots: no time pressure, a fly-by counts, and
    grasping on the floor (0.5 a step) is an easy plateau."""

    def __call__(self, s, goal):
        p = goal.progress
        if p.at_target:
            return 1.0, dict(at_target=1.0)
        terms = dict(reach=p.reach / 4, grasp=p.grasped / 4, place=p.place / 4)
        return sum(terms.values()), terms
