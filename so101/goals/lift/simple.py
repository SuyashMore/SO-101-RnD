from so101.goals.base import Reward


class Simple(Reward):
    """Per step: reach + grasped + 2 * height - self_collision, so 0..4 (reach, grasp and height each 0..1;
    height only counts while grasped). Fixed-length episodes: success doesn't end them, so holding the
    cube up longer just earns more. Each part pays more than the last: on the floor in the jaws is ~2,
    held 5 cm up 4."""

    def __init__(self, self_collision=0.5):
        self.self_collision = self_collision

    def __call__(self, s, goal):
        p = goal.progress
        terms = dict(reach=p.reach, grasp=float(p.grasped), lift=2.0 * p.height,
                     self_collision=-self.self_collision * s.self_collision)
        return sum(terms.values()), terms
