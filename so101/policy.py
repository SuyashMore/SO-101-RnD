"""SB3 policy for the tasks: MlpPolicy with its action mean kept inside the action space."""

import torch
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class BoundedMeanPolicy(ActorCriticPolicy):
    """MlpPolicy whose Gaussian mean is squashed into the action space: mid + half * tanh(net output).

    PPO clips sampled actions to the bounds before the env sees them, but not the mean. A mean past a bound
    then changes nothing the env sees, so nothing holds it back and it drifts: in carry.staged the gripper
    mean (range 0..1) reached 4, sampled "close" under 1% of the time, and the policy never learned to
    grasp. Squashed, it can't leave the range, the push toward a bound fades as tanh flattens, and at the
    start every action is mid-range (the gripper half open). Samples are still Gaussian around it and
    clipped, so log-probs are unchanged."""

    def __init__(self, observation_space, action_space, *args, **kwargs):
        super().__init__(observation_space, action_space, *args, **kwargs)
        low = torch.as_tensor(action_space.low, dtype=torch.float32)
        high = torch.as_tensor(action_space.high, dtype=torch.float32)
        self._mid, self._half = (high + low) / 2, (high - low) / 2

    def _get_action_dist_from_latent(self, latent_pi):
        if not isinstance(self.action_dist, DiagGaussianDistribution):
            return super()._get_action_dist_from_latent(latent_pi)
        out = self.action_net(latent_pi)
        mean = self._mid.to(out.device) + self._half.to(out.device) * torch.tanh(out)
        return self.action_dist.proba_distribution(mean, self.log_std)
