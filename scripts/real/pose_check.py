"""Compare the two arms' poses before teleop: the follower moves to the leader's pose as soon as it starts.

    python -m scripts.real.pose_check
"""

from scripts.real.arms import JOINTS, open_bus, read

poses = {}
for arm in ("leader", "follower"):
    bus = open_bus(arm)
    poses[arm] = read(bus)
    bus.disconnect(disable_torque=False)
for j in JOINTS:
    lead, follow = poses["leader"][j], poses["follower"][j]
    print(f"{j:14} leader {lead:7.1f}  follower {follow:7.1f}  diff {lead - follow:7.1f}")
