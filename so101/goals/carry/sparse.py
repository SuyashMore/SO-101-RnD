from so101.goals.base import Reward


class Sparse(Reward):
    """1 per step at the target, else 0. The plain task; too sparse to learn from."""

    def __call__(self, s, goal):
        at = float(goal.progress.at_target)
        return at, dict(at_target=at)
