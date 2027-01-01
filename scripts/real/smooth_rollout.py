"""lerobot-rollout with smoother hand-overs between ACT plans and a low-pass filter on the goal positions.

Takes the same arguments as lerobot-rollout. SMOOTH_TAU sets the filter's time
constant in seconds (default 0.15, 0 turns it off): larger is smoother but lags
more. The robot's max_relative_target cap still applies after the filter.

BLEND_STEPS sets over how many control steps an ACT policy cross-fades from its
previous plan into a new one (default 10, about 1/3 s at 30 fps; 0 turns it off).
Unlike temporal ensembling, it only touches the hand-over between two plans. It
needs n_action_steps above 1 and below the chunk size.
"""

import math
import os
import time
from collections import deque

import torch

from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.scripts.lerobot_rollout import main

TAU = float(os.environ.get("SMOOTH_TAU", "0.15"))
BLEND = int(os.environ.get("BLEND_STEPS", "10"))
_send = SOFollower.send_action
_select = ACTPolicy.select_action
_reset = ACTPolicy.reset


@torch.no_grad()
def blended_select_action(self, batch):
    if self.config.temporal_ensemble_coeff is not None or BLEND <= 0:
        return _select(self, batch)
    self.eval()
    if len(self._action_queue) == 0:
        n = self.config.n_action_steps
        chunk = self.predict_action_chunk(batch).clone()
        # What the previous plan would have done next.
        tail = getattr(self, "_old_tail", None)
        if tail is not None:
            k = min(tail.shape[1], n)
            weight = torch.arange(1, k + 1, device=chunk.device, dtype=chunk.dtype) / (k + 1)
            weight = weight.view(1, k, 1)
            chunk[:, :k] = (1 - weight) * tail[:, :k] + weight * chunk[:, :k]
        self._old_tail = chunk[:, n : n + BLEND] if chunk.shape[1] > n else None
        self._action_queue = deque(chunk[:, :n].transpose(0, 1), maxlen=n)
    return self._action_queue.popleft()


def blended_reset(self):
    self._old_tail = None
    _reset(self)


def smooth_send_action(self, action):
    now = time.monotonic()
    if not hasattr(self, "_smooth"):
        # Start from where the arm is, so the first command is filtered too.
        present = self.bus.sync_read("Present_Position", num_retry=self.config.num_read_retries)
        self._smooth = {f"{motor}.pos": float(pos) for motor, pos in present.items()}
        self._smooth_time = now - 1 / 30
    # Cap dt so that a pause does not let the next command through unfiltered.
    dt = min(now - self._smooth_time, 0.1)
    self._smooth_time = now
    alpha = 1.0 if TAU <= 0 else 1.0 - math.exp(-dt / TAU)

    filtered = dict(action)
    for key, value in action.items():
        if key in self._smooth:
            self._smooth[key] += alpha * (float(value) - self._smooth[key])
            filtered[key] = self._smooth[key]
    return _send(self, filtered)


SOFollower.send_action = smooth_send_action
ACTPolicy.select_action = blended_select_action
ACTPolicy.reset = blended_reset

if __name__ == "__main__":
    print(f"Smoothing follower commands, time constant {TAU} s, plan cross-fade {BLEND} steps")
    main()
