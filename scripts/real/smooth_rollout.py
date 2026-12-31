"""lerobot-rollout with a low-pass filter on the follower's goal positions.

Takes the same arguments as lerobot-rollout. SMOOTH_TAU sets the filter's time
constant in seconds (default 0.15, 0 turns it off): larger is smoother but lags
more. The robot's max_relative_target cap still applies after the filter.
"""

import math
import os
import time

from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.scripts.lerobot_rollout import main

TAU = float(os.environ.get("SMOOTH_TAU", "0.15"))
_send = SOFollower.send_action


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

if __name__ == "__main__":
    print(f"Smoothing follower commands, time constant {TAU} s")
    main()
